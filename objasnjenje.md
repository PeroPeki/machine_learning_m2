# Objašnjenje projekta (M1 gotov, M2 kreće)

Predviđamo hoće li hotelska rezervacija biti otkazana (`is_canceled`, 1 = otkazano) na Hotel Booking Demand datasetu (dva hotela u Portugalu, dolasci od srpnja 2015. do kolovoza 2017.). Predviđamo prije dolaska gosta, i to je razlog za većinu odluka u M1.

Sav M1 kod je u `notebooks/m1_data_preparation.ipynb`. Mape `src/` i `slides/` su prazne, M2 još nije započet.

---

## 0. Prije nego kreneš s M2

### Rokovi i pravila predaje

- **Predaja: 13.12.2026. do 23:59** na nonio, jedan `.zip` (`.ipynb`, `.csv`, `.doc`, `.ppt`). Ime: `ImePrezime_broj_ImePrezime_broj`.
- **Prezentacija: 14. ili 15.12.**, 10 minuta, ppt. Slot se bira preko forme na noniu. Svi članovi moraju podjednako sudjelovati.
- Izvještaj ima najviše 10 stranica, kratko i objektivno.
- M2 nosi 25% ocjene, M1 je nosio 15%.
- Grupe ostaju iste kao u M1 ("The groups formed in the M1 remain unchanged"). Tekst M2 spominje "two elements of the group", a vas je troje. Najvjerojatnije je to ostatak iz prošlogodišnjeg teksta, ali pitaj profesora ako nisi siguran.

### Što M2 traži (točke iz `docs/Practical_Project_M2_26_27.docx`)

**2.1 Supervised**
1. Shortlist klasifikatora s obrazloženjem: zašto baš ti, s obzirom na to da je problem binarna klasifikacija.
2. Priprema podataka koja pomaže klasifikatorima. To je većinom već gotovo u M1.
3. Cross-validation pri usporedbi kandidata.
4. Fine-tuning hiperparametara.
5. Metrike odabrane prema svojstvima dataseta. Kod nas je to neuravnoteženost klasa.
6. Obrazložena usporedba modela.

**2.2 Unsupervised**
1. Provjeriti poboljšava li clustering kao korak preprocessinga klasifikatore iz 2.1. Primjer je u `annex1_M2.pdf`: KMeans u `Pipeline`u ispred LogisticRegression, a broj klastera k bira se preko `GridSearchCV`.
2. Probati više algoritama clusteringa (`annex2_M2.pdf` je pregledni rad o algoritmima).
3. Pripremiti podatke za clustering.
4. Ocijeniti clustering unsupervised metrikama: silhouette, Davies-Bouldin, Calinski-Harabasz, inertia.

### Pravila iz M1 koja vrijede i u M2 (iz `CLAUDE.md`)

- **Test set (2017.) se koristi samo jednom, za završnu evaluaciju.** Sav izbor modela i tuning ide preko CV-a na trainu.
- Preprocessing (`ColumnTransformer`) mora biti unutar `Pipeline`a s modelom, da se u svakom foldu fita samo na trening dijelu.
- `RANDOM_STATE = 42` svugdje.
- Relativne putanje (`../data/...`), slike u `report/figures/` s prefiksom `m2_`.
- Sve što se predaje je na engleskom, bez em-dasheva, jednostavnim rečenicama, i uvijek s objašnjenjem zašto je nešto napravljeno.
- Odluke iz M1 (leakage stupci, split, duplikati) se ne mijenjaju bez dogovora cijelog tima.

### Okruženje

- `.venv` već postoji (scikit-learn 1.9.1, pandas 2.3.3). Aktivacija: `source .venv/bin/activate`.
- `data/interim/` i `data/processed/` nisu u gitu, generira ih M1 notebook. Ako ih nema, pokreni M1 notebook s Restart & Run All.

---

## 1. Moj dio M1 (Part 1, sekcije 1 do 9)

Ovo moraš znati objasniti na prezentaciji i braniti ako netko pita.

### Dataset (sekcija 2)
- Izvor: Antonio, Almeida i Nunes (2019), *Data in Brief* 22. Preuzet s Kagglea, licenca CC BY 4.0.
- 119,390 redaka i 32 stupca. Nakon micanja leakagea ostaju 24 featurea, nakon Karlovog dijela 23. Zahtjev je 8 do 30.
- Ima sve tipove atributa: numeričke (`lead_time`, `adr`), kategoričke (`hotel`, `market_segment`, `deposit_type`) i ordinalne (`arrival_date_month`, `meal`).

### Kvaliteta podataka (sekcija 4)
U ovoj sekciji sam samo prijavio probleme, rješavao ih je Karlo.
- `company` nedostaje u 94% redaka, `agent` u 14%. Pretpostavka je da prazno znači "nema agenta ili tvrtke".
- 31,994 redaka su točne kopije drugog retka (na svih 32 stupca). Dataset nema ID rezervacije, pa se ne zna jesu li to grupne rezervacije ili dupli zapisi. Part 2 traži duplikate tek nakon micanja leakage stupaca, pa ih nađe više (36,228).
- 715 rezervacija ima 0 noćenja. Karlo ih zadržava kao day-use rezervacije.
- 180 rezervacija ima 0 gostiju, jedna ima negativnu cijenu, a jedna `adr` od 5,400 EUR po noći.
- U `meal`, `market_segment` i `distribution_channel` postoji kategorija `Undefined`.

### Target (sekcija 5)
- U cijelom datasetu je 37% otkazano (City Hotel 41.7%, Resort Hotel 27.8%).
- Zato je zaključak bio da sama accuracy nije dovoljna i da u M2 treba gledati ROC-AUC, precision, recall i F1.

### Leakage (sekcija 6), najvažnija odluka mog dijela
Moment predviđanja je "prije dolaska", pa sve što se zna tek na check-inu ili kasnije mora van. Maknuto je 6 stupaca:

| Stupac | Zašto |
|---|---|
| `reservation_status` | to je target napisan drugačije (Canceled/No-Show = 1, Check-Out = 0) |
| `reservation_status_date` | datum tog statusa |
| `assigned_room_type` | sobu dodjeljuje hotel na check-inu |
| `booking_changes` | broji promjene do check-ina ili otkazivanja (paper, Table 1) |
| `country` | hotel često ispravi državu tek na check-inu (paper, str. 45; str. 46 pokazuje da se distribucija države razlikuje između otkazanih i neotkazanih); PRT ima 56.6% otkazivanja, ostali 23.6% |
| `required_car_parking_spaces` | nijedna od ~7,400 rezervacija s parkingom nije otkazana, što upućuje na to da se upisuje na dolasku |

Za `country` i parking to je **naša interpretacija**, ne tvrdnja iz papera. Tako to i treba reći ako netko pita. I to da je PRT "default" država je pretpostavka.

`days_in_waiting_list` je **zadržan** (odluka tima, prosinac 2026.). Zna se prije dolaska, a rezervacije koje su čekale otkazuju se u 64% slučajeva, ostale u 36%.

### Vremenski split (sekcija 7)
- Train su dolasci iz 2015. i 2016. (78,703 retka, 36.2% otkazano). Test je 2017. (40,687 redaka, 38.7%), samo siječanj do kolovoz jer podaci tamo završavaju.
- Zašto vremenski, a ne random: model se u stvarnosti trenira na prošlosti i koristi na budućim rezervacijama. Usput identični redovi iz istog razdoblja ne završe u oba seta.

### EDA, samo na trainu (sekcija 8)
- **Lead time:** medijan je 113 dana za otkazane i 41 za neotkazane. Distribucija ima dug desni rep, pa Jakub koristi log transformaciju.
- **Deposit type:** `Non Refund` se otkazuje u 99% slučajeva. Nakon micanja duplikata ostane samo 657 takvih redaka (prije 10,461), ali je stopa i dalje 93.6%. Duplikati objašnjavaju **broj** redaka, a ne visoku **stopu**. Deposit ostaje jak signal.
- **Market segment:** prije micanja duplikata `Groups` ima 62%, a direct i corporate najmanje. **Nakon micanja duplikata `Groups` pada na 34%, otprilike koliko i Online TA (33%), a Offline TA/TO pada s 34% na 15%.** Prave razlike su između online (33%) i direct/corporate/offline (12 do 15%). Notebook to sad jasno kaže (sekcije 8.2 i 10).
- **Mjesec:** otkazivanja su najniža zimi (siječanj oko 25%), a najviša od lipnja do listopada i u travnju (37.5 do 39.6%). Zato je mjesec ordinalni feature.
- **Korelacije:** nijedan numerički atribut nije jako koreliran s targetom. Najjači su `lead_time` (+0.33), `total_of_special_requests` (−0.25) i `previous_cancellations`. Model mora kombinirati više slabih signala. `days_in_waiting_list` ima korelaciju samo 0.07, jer je gotovo uvijek 0, ali usporedba grupa pokazuje jasnu razliku.

Slike su u `report/figures/p1_*.png`.

---

## 2. Što su Karlo i Jakub napravili, a tiče se mene u M2

### Karlo (Part 2): na čemu M2 radi

- **Duplikati su maknuti iz oba seta.** Train pada s 78,703 na 52,534 retka, a stopa otkazivanja s 36.2% na **25.9%**. Test pada na 30,628 redaka s **32.5%** otkazivanja.
  - Posljedica za M2: klase su neuravnoteženije nego što sam napisao u Partu 1 (26:74, a ne 37:63). Na tome se temelji izbor metrika i `class_weight`.
  - Druga posljedica: test ima primjetno više otkazivanja od traina. To nije sezonski efekt, jer train za iste mjesece (siječanj do kolovoz) ima 26.4%. Rezultat na testu će vjerojatno biti nešto drugačiji od CV rezultata, i to treba objasniti promjenom kroz vrijeme, a ne greškom u modelu.
  - Micanje duplikata iz testa je svjestan kompromis i notebook to sad tako i kaže.
- **Nevaljani redovi** (0 gostiju, `adr > 1000`) maknuti su samo iz traina, što daje 52,430 redaka. Rezervacije s 0 noćenja i cijenom 0 su zadržane. Test se ne čisti, jer bi model u stvarnosti dobio i takve rezervacije.
- **`prepare_features`** se jednako primjenjuje na train i test:
  - `children` NaN postaje 0, a `agent` i `company` postaju `has_agent` i `has_company`.
  - Negativan `adr` postaje 0. `meal` Undefined postaje SC, a Undefined u segmentu i kanalu postaje NaN.
  - Novi featurei su `total_nights`, `total_guests`, `is_family`, `has_agent` i `has_company` (ukupno pet).
  - Maknuti su `arrival_date_year`, `arrival_date_week_number`, `stays_in_week_nights`, `children`, `babies`, `agent` i `company`.
- Rezultat su `data/interim/train_clean.csv` (52,430 × 23 featurea + target) i `test_clean.csv` (30,628).

### Jakub (Part 3): alat koji koristiš u M2

- `ColumnTransformer` s 5 grupa (23 featurea ulaze, 43 stupca izlaze):

| Grupa | Stupci | Što radi |
|---|---|---|
| log | `lead_time`, `adr`, `total_nights`, `previous_cancellations`, `previous_bookings_not_canceled`, `days_in_waiting_list` | median imputer, log1p, StandardScaler |
| num | `arrival_date_day_of_month`, `stays_in_weekend_nights`, `adults`, `total_guests`, `total_of_special_requests` | median imputer, StandardScaler |
| ord | `arrival_date_month`, `meal` | most-frequent imputer, OrdinalEncoder u prirodnom redoslijedu, StandardScaler |
| nom | `hotel`, `market_segment`, `distribution_channel`, `reserved_room_type`, `deposit_type`, `customer_type` | most-frequent imputer, OneHot (`min_frequency=0.01`, rijetke kategorije idu u "infrequent") |
| bin | `is_repeated_guest`, `has_agent`, `has_company`, `is_family` | passthrough |

- **Baseline** (5-fold StratifiedKFold na trainu, preprocessing unutar Pipelinea):

| Model | Accuracy | ROC-AUC | F1 |
|---|---|---|---|
| Dummy (most frequent) | 0.741 | 0.500 | 0.000 |
| Logistic regression | 0.803 | 0.785 | 0.497 |

  Rezultat je isti na tri decimale i nakon vraćanja `days_in_waiting_list`.

  Ovo je **referentna točka za M2**: svaki model iz shortliste mora biti bolji od LogReg 0.785 AUC i 0.497 F1. Dummy pokazuje zašto je accuracy varljiva, jer 74% dobiješ uvijek govoreći "nije otkazano".

- **Spremljeno za M2:**
  - `data/processed/preprocessor.joblib` je **već fitan na cijelom trainu**.
  - `data/processed/train_prepared.csv` i `test_prepared.csv` su već transformirani (43 stupca + target).

---

## 3. Kako krenuti s M2 (konkretno)

### Korak 1: učitavanje i preprocessor

```python
import joblib, pandas as pd
from sklearn.base import clone

train = pd.read_csv("../data/interim/train_clean.csv")
test = pd.read_csv("../data/interim/test_clean.csv")
X_train, y_train = train.drop(columns="is_canceled"), train["is_canceled"]
X_test, y_test = test.drop(columns="is_canceled"), test["is_canceled"]

preprocessor = clone(joblib.load("../data/processed/preprocessor.joblib"))  # nefitana kopija
```

**Bitno:** `cross_validate` i `GridSearchCV` same rade `clone`, pa je joblib unutar `Pipeline`a u redu. Problem nastaje samo ako na njemu zoveš `.transform` prije CV-a. Isti problem ima `*_prepared.csv`: skaliranje i encoder naučeni su na cijelom trainu, uključujući buduće validacijske foldove. Eksplicitni `clone()` je samo za sigurnost. Druga opcija je kopirati definiciju iz ćelija 53 i 56 M1 notebooka u `src/preprocessing.py`, da je oba notebooka dijele.

`*_prepared.csv` koristi samo za pregled i vizualizaciju. **Svaki CV, uključujući clustering kao preprocessing, ide na `train_clean.csv` kroz `Pipeline`.**

### Korak 2: supervised (2.1)

- **Metrike:** pozitivna klasa je 25.9%, pa kao glavnu metriku za tuning uzmi **ROC-AUC** ili **F1 za otkazane**, a uz to prikaži precision, recall, PR-AUC (`average_precision`) i confusion matrix. Accuracy samo usporedbe radi, uz Dummy. U izvještaju objasni zašto (dummy primjer).
- **Shortlist (prijedlog, svaki s jednom rečenicom obrazloženja):**
  - Logistic Regression: linearni baseline, interpretabilan, već imamo rezultat.
  - KNN: distance-based, podaci su skalirani. Spor je na 52k redaka pa drži k i grid malim.
  - Decision Tree: hvata nelinearnosti i interakcije (npr. deposit × segment), interpretabilan.
  - Random Forest: ansambl stabala, robustan, malo podešavanja.
  - Gradient boosting (`HistGradientBoostingClassifier`): obično najjači na tabličnim podacima i brz.
  - SVM: `SVC` s RBF kernelom je na 52k redaka vrlo spor. Ili `LinearSVC`, ili RBF na poduzorku, i to treba reći.
- **Neuravnoteženost:** `class_weight="balanced"` gdje postoji, i/ili kasnije podešavanje praga odluke.
- **CV:** `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`, isto kao Jakubov baseline, da su brojke usporedive. Tuning preko `GridSearchCV` ili `RandomizedSearchCV` s param gridom po modelu (`model__C`, `model__max_depth`, ...).
- **Završno:** najbolji model (ili 2 do 3 najbolja) fitaš na cijelom trainu i **jednom** evaluiraš na testu. Razliku CV-a i testa objasni pomakom 25.9% → 32.5%.

### Korak 3: unsupervised (2.2)

- Ideja iz annexa 1: `Pipeline([("prep", preprocessor), ("kmeans", KMeans(k)), ("model", clf)])`. `KMeans.transform` pretvara svaki redak u udaljenosti do k centroida i to ide u klasifikator. `k` biraš kroz `GridSearchCV` po istoj metrici kao u 2.1.
- Varijanta koja je kod nas vjerojatno bolja: udaljenosti ili cluster label **dodati** postojećim featureima, umjesto da ih zamijene (`FeatureUnion` ili `ColumnTransformer` s passthroughom). Usporedi obje s klasifikatorom bez clusteringa, pod istim CV-om.
- **Više algoritama:** KMeans (ili MiniBatchKMeans), GaussianMixture (ima `predict_proba`, pa daje "mekane" featuree) i Birch (ima `transform`/`predict`). **DBSCAN i Agglomerative nemaju `predict` za nove podatke**, pa ih je teško koristiti kao preprocessing na testu. Može ih se koristiti samo za analizu strukture, i to treba napomenuti.
- **Unsupervised metrike:** inertia/elbow, silhouette (na 52k redaka računaj sa `sample_size=` jer je O(n²)), Davies-Bouldin, Calinski-Harabasz. Uz to, kao zanimljivost, stopa otkazivanja po klasteru.
- **Priprema za clustering:** ima ekstremnih vrijednosti nakon skaliranja (`adults` do 77 SD, `previous_cancellations` do 22 SD), a KMeans je osjetljiv na outliere. Kandidati za dodatnu pripremu su clipanje outliera i PCA prije clusteringa. To pokriva točku "data must be prepared to enhance the performance of the algorithms".

### Probno pokretanje (9.12., 5-fold CV na trainu, samo provjera da sve radi)

| Pipeline | ROC-AUC | F1 |
|---|---|---|
| prep + LogReg | 0.785 | 0.497 |
| prep + HistGradientBoosting (default) | 0.826 | 0.576 |
| prep + KMeans(20) + LogReg (udaljenosti **zamjenjuju** featuree) | 0.747 | |

- Boosting bez ikakvog tuninga je već znatno bolji od baselinea, pa je dobar kandidat za shortlist.
- KMeans koji zamjenjuje featuree je lošiji od baselinea. To potvrđuje da treba probati varijantu u kojoj se udaljenosti **dodaju**. Usput, LogReg na sirovim udaljenostima javlja ConvergenceWarning, pa nakon KMeansa stavi `StandardScaler` ili povećaj `max_iter`.
- Ovo nije rezultat za izvještaj. Pravi rezultati idu iz M2 notebooka s tuningom.

---

## 4. Na što paziti

- Test se ne dira dok model nije izabran. Ni za EDA, ni za odabir k.
- Svi fitani koraci idu unutar `Pipeline`a, inače CV rezultati izgledaju bolje nego što jesu.
- 25.9% u trainu i 32.5% u testu: ne gledaj samo accuracy. Kod usporedbe s testom napomeni promjenu kroz vrijeme.
- Iste brojke u notebooku, izvještaju i slajdovima: sve tvrdnje potkrijepi outputom iz notebooka.
- Rok je 13.12. Dogovori s Karlom i Jakubom tko radi 2.1, tko 2.2, a tko izvještaj i slajdove. U prezentaciji svi trebaju imati podjednako vremena.

---

## 5. Što je ispravljeno u M1 (9.12.2026.)

Tim je pristao na sve ispravke. Notebook je ponovno pokrenut, a `data/interim/`, `data/processed/` i `report/figures/` generirani su ispočetka. Prolazi bez grešaka, a sve brojke u tekstu odgovaraju outputima. Stara verzija ne postoji nigdje osim u git povijesti (zadnji commit).

**Promjena odluke:** `days_in_waiting_list` je vraćen kao feature (log grupa). Leakage je sada 6 stupaca. Posljedično: 24 featurea nakon leakagea, 23 nakon Parta 2, 43 stupca nakon pipelinea; train 52,430, test 30,628. Baseline je nepromijenjen (0.803 / 0.785 / 0.497).

**Part 1:** točan broj duplikata (31,994) i objašnjenje zašto Part 2 nađe 36,228; 0 noćenja dodano kao otvoreno pitanje; PRT kao "default" označen kao pretpostavka; sekcija 8.2 i sažetak više ne tvrde da je segment jak signal bez ograde; ispravljena tvrdnja o korelaciji noćenja; nova tablica za `days_in_waiting_list` u sekciji 6.

**Part 2:** ispravljena tvrdnja o `Non Refund`; dodane stope po segmentu nakon micanja duplikata i dokaz da pomak train/test nije sezonski (26.4% vs 32.5%); micanje duplikata iz testa opisano kao kompromis; objašnjeno zadržavanje cijene 0 i 0 noćenja; "pet novih featurea"; ispisane korelacije zadržanih parova (0.79, 0.83).

**Part 3:** `days_in_waiting_list` u log grupi; ograničenje ordinalnog mjeseca i outlier od `log1p(adr = 0)`; točan opis `handle_unknown`; objašnjenje shuffled CV-a unutar traina; jasno pravilo da se `*_prepared.csv` ne koristi u CV-u.

**Reference na paper** (provjereno u originalu): "dan prije dolaska" je na str. 42 i 45 (prije pisalo 41 i 42); država se ispravlja na check-inu na str. 45 (prije pisalo 44); NULL u `agent`/`company` znači "not applicable" na str. 45 (prije označeno kao naša pretpostavka). Table 1 je na str. 43-45.

---

## 6. Što je u kojem fileu

| Putanja | Sadržaj |
|---|---|
| `CLAUDE.md` | pravila projekta, M1 odluke, konvencije |
| `README.md` | opis zadatka, tim, struktura, pokretanje |
| `requirements.txt` | pandas, numpy, matplotlib, seaborn, scikit-learn, joblib, jupyter |
| `docs/` | tekstovi zadataka: M1 pdf, M2 docx, `annex1_M2.pdf` (clustering kao preprocessing, Géron pogl. 9), `annex2_M2.pdf` (pregled algoritama clusteringa, Xu i Tian 2015) |
| `data/raw/hotel_bookings.csv` | originalni podaci, ne mijenjaju se |
| `data/interim/train_raw.csv`, `test_raw.csv` | nakon leakagea i splita (78,703 / 40,687) |
| `data/interim/train_clean.csv`, `test_clean.csv` | nakon Karlovog čišćenja (52,430 / 30,628), **ulaz za M2** |
| `data/processed/*_prepared.csv` | transformirani podaci, 43 stupca + target |
| `data/processed/preprocessor.joblib` | fitani `ColumnTransformer` (za CV koristi `clone`) |
| `notebooks/m1_data_preparation.ipynb` | cijeli M1, 69 ćelija |
| `report/figures/p1_*.png` | 4 slike iz Part 1 |
| `src/`, `slides/` | prazno, za M2 |
