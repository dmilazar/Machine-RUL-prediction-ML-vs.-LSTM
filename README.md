# Predviđanje preostalog vijeka trajanja (RUL) turboventilatorskih motora

Usporedba klasičnog strojnog učenja (**LightGBM**) i dubokog učenja (**LSTM**) za predviđanje
koliko ciklusa (letova) motoru preostaje do kvara (_Remaining Useful Life_, RUL).

## Problem

Svaki motor počinje rad ispravan, a u nekom trenutku se pojavi kvar koji se postupno pogoršava.
Senzori (temperature, tlakovi, brzine vrtnje, protok goriva…) bilježe stanje motora u svakom ciklusu.

Zadatak: na temelju dosadašnje povijesti senzora jednog motora predvidjeti **koliko mu je ciklusa
preostalo do kvara**. To je problem **regresije** (predviđa se broj, a ne kategorija).

Kasno predviđanje (model misli da motor ima više vremena nego što stvarno ima) opasnije je od
ranog, pa se uz RMSE koristi i NASA score, koji kasne pogreške kažnjava strože.

## Podaci

**NASA C-MAPSS** (_Turbofan Engine Degradation Simulation Data Set_), NASA Prognostics Center of Excellence.
Podaci su **simulirani** simulatorom velikog komercijalnog turboventilatorskog motora, uz dodani šum senzora.
Izvorni rad: Saxena i sur., _Damage Propagation Modeling for Aircraft Engine Run-to-Failure Simulation_, PHM 2008
(nalazi se u `data/CMAPSS/`).

| skup  | motori (train / test) | radni uvjeti | vrste kvara         |
| ----- | --------------------- | ------------ | ------------------- |
| FD001 | 100 / 100             | 1            | 1 (HPC)             |
| FD002 | 260 / 259             | 6            | 1 (HPC)             |
| FD003 | 100 / 100             | 1            | 2 (HPC, ventilator) |
| FD004 | 249 / 248             | 6            | 2 (HPC, ventilator) |

Svaki redak je **jedan ciklus jednog motora**: ID motora, ciklus, 3 radne postavke i 21 senzor.

- `train_FDxxx.txt`: svaki motor radi **do kvara**.
- `test_FDxxx.txt`: zapis svakog motora prekinut je **prije kvara**.
- `RUL_FDxxx.txt`: stvarni RUL svakog testnog motora u zadnjem zabilježenom ciklusu.

Projekt trenutno koristi **FD001**. Podaci su već uključeni u repozitorij.

## Struktura projekta

```
├── data/CMAPSS/              # izvorni NASA podaci + readme + rad (PDF)
├── common/                   # zajednički kod za oba pristupa
│   ├── data_preprocessing.py # učitavanje, RUL oznake, odabir i skaliranje značajki
│   ├── eda.py                # eksploratorna analiza → common/figures/
│   └── metrics.py            # RMSE i NASA score
├── ML/                       # LightGBM pristup
│   ├── features.py           # rolling značajke (prosjek i std zadnjih 5 i 10 ciklusa)
│   ├── train_lgbm.py         # unakrsna validacija, finalni model, evaluacija
│   └── results/              # predikcije i graf važnosti značajki
├── LSTM/                     # LSTM pristup (PyTorch)
│   ├── dataset.py            # 30-ciklusni prozori, podjela po motorima, DataLoaderi
│   ├── model.py              # LSTM model
│   ├── train.py              # treniranje s ranim zaustavljanjem, evaluacija
│   └── results/              # predikcije, težine modela, krivulja učenja
├── compare.py                # usporedba oba modela → results/
├── NOTES.txt                 # bilješke o podacima
└── requirements.txt
```

## Pristup

### Zajednička priprema (`common/`)

- **RUL oznake:** za train skup RUL = zadnji ciklus − trenutni ciklus, **ograničen na 125**.
  Na početku života motor je ispravan i senzori ne pokazuju trošenje, pa točan broj (npr. 250) ionako nije predvidiv.
- **Odabir značajki:** izbacuju se senzori koji se (gotovo) ne mijenjaju → 17 korisnih stupaca na FD001.
- **Skaliranje:** `StandardScaler` (prosjek 0, std 1), naučen **samo na train** skupu.

### LightGBM (`ML/`)

- Model vidi **jedan redak (ciklus) odjednom**, pa mu se povijest daje ručno izrađenim **rolling značajkama**:
  prosjek i standardna devijacija svakog senzora u zadnjih 5 i 10 ciklusa → ukupno **78 ulaznih stupaca**.
- **Unakrsna validacija s 5 preklopa (`GroupKFold`) po motorima**: svi ciklusi jednog motora uvijek su na istoj strani,
  inače bi gotovo identični ciklusi "procurili" između treninga i validacije.
- **Rano zaustavljanje** u svakom preklopu određuje najbolji broj stabala, a finalni model se trenira na svih 100 motora.

### LSTM (`LSTM/`)

- Model čita **niz od zadnjih 30 ciklusa** i sam uči što zapamtiti, pa nisu potrebne ručne rolling značajke.
- Arhitektura: 2-slojni LSTM (64 skrivene jedinice, dropout 0.2) → potpuno povezani sloj → jedan broj (RUL). ≈ 56.600 parametara.
- Podjela train skupa **po motorima**: 80 za treniranje, 20 za validaciju.
- Adam (lr = 0.001), MSE gubitak, **rano zaustavljanje** (strpljenje 15 epoha), vraćanje najboljih težina.

### Evaluacija

Oba modela ocjenjuju se na **zadnjem ciklusu svakog od 100 testnih motora** (jedino tu je poznat stvarni RUL),
predikcije su ograničene na [0, 125].

## Rezultati (FD001, testni skup)

| model    |    RMSE ↓ | NASA score ↓ |     MAE ↓ | kasnih > 20 ciklusa |
| -------- | --------: | -----------: | --------: | ------------------: |
| LightGBM |     17.54 |        593.5 |     12.71 |                  12 |
| **LSTM** | **14.36** |    **343.5** | **10.61** |               **9** |

RMSE po fazi života motora (stvarni RUL):

| faza               |  LightGBM |      LSTM |
| ------------------ | --------: | --------: |
| 0–25 (kritično)    |     15.61 |  **2.49** |
| 25–50              |     13.39 |  **8.73** |
| 50–75              | **16.14** |     21.23 |
| 75–100             | **17.88** |     19.01 |
| 100–125 (ispravno) |     20.12 | **13.78** |

**Zaključci:**

- LSTM je ukupno bolji, a posebno je točan **blizu kvara**, gdje je točnost najvažnija.
- Oba modela najteže procjenjuju srednji dio života, kada se trošenje tek počinje vidjeti u senzorima.
- Nekoliko velikih promašaja čini velik dio NASA scorea (5 najgorih motora ≈ 42–49 %).

## Pokretanje

Potreban je Python 3.10+ (razvijeno na Pythonu 3.14).

```bash
# 1. virtualno okruženje i paketi
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 2. (opcionalno) eksploratorna analiza → common/figures/
python common/eda.py

# 3. treniranje i evaluacija oba modela
python ML/train_lgbm.py            # → ML/results/
python LSTM/train.py               # → LSTM/results/  (nekoliko sekundi na CPU-u, koristi GPU ako postoji)

# 4. usporedba → results/
python compare.py
```

Sve naredbe pokreću se iz **korijenskog direktorija projekta**.
