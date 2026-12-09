# Proyecto_ML_Engineering_DSRP_III_2026_Fraud_Detection

> Proyecto final — **Machine Learning Engineering III y IV**,
> DataScienceResearchPeru (cohorte 2026). Deteccion de fraude en
> transacciones de dinero movil (dataset simulado **PaySim**).

> **v2.0.0 — continuidad curso IV:** el curso IV (Ingenieria de Software
> para ML) pide el **mismo dataset y problema de ML** que el curso III
> (PaySim, clasificacion binaria `isFraud`), pero con foco en
> **despliegue**: API de prediccion (FastAPI), contenerizacion (Docker),
> CI/CD (GitHub Actions) y monitoreo de aplicacion (Prometheus + Grafana),
> sobre el mismo modelo campeon ya entrenado en el curso III (`v1.0.0`).
> Ver seccion [m](#m-diccionario-de-features-para-predict-fastapi) en
> adelante para la capa de despliegue agregada en esta version.

> **Estado del proyecto:** pipeline de ML completo ejecutado de inicio a
> fin sobre el dataset real de PaySim (notebooks 1-4). Resultados,
> hallazgos de interpretabilidad y reportes de drift son reales (seccion
> [f](#f-resultados--metricas-offline-y-online) en adelante). Por
> limitaciones de computo del equipo de desarrollo, el entrenamiento usa
> una submuestra representativa de la referencia (ver nota en la
> seccion f) — la evaluacion online usa el 100% de produccion, sin
> submuestrear. La capa de despliegue (API, Docker, CI/CD, monitoreo de
> aplicacion) agregada en v2.0.0 fue construida y probada de punta a
> punta localmente (ver secciones m-o).

---

## Tabla de contenido

1. [Problema de ML](#a-problema-de-ml)
2. [Diagrama de flujo del proyecto](#b-diagrama-de-flujo-del-proyecto)
3. [Dataset y diccionario de datos](#c-dataset-y-diccionario-de-datos)
4. [Tecnicas de optimizacion de hiperparametros](#d-tecnicas-de-optimizacion-de-hiperparametros)
5. [Model Card](#e-model-card)
6. [Resultados — metricas offline y online](#f-resultados--metricas-offline-y-online)
7. [Interpretabilidad del modelo](#g-interpretabilidad-del-modelo)
8. [Conclusiones](#h-conclusiones)
9. [MLflow — experimentos](#i-mlflow--experimentos)
10. [Monitoreo y app de drift](#j-monitoreo-y-app-de-drift)
11. [Estructura del repositorio](#k-estructura-del-repositorio)
12. [Estrategia de Git](#l-estrategia-de-git)
13. [Diccionario de features para `/predict` (FastAPI)](#m-diccionario-de-features-para-predict-fastapi)
14. [Arquitectura y stack tecnologico de despliegue](#n-arquitectura-y-stack-tecnologico-de-despliegue)
15. [Monitoreo de la aplicacion (Prometheus + Grafana)](#o-monitoreo-de-la-aplicacion-prometheus--grafana)
16. [Como reproducir](#como-reproducir)

---

## a. Problema de ML

**Tipo de problema:** aprendizaje **supervisado**, subtipo **clasificacion
binaria**.

**Target:** `isFraud` — si una transaccion de dinero movil es fraudulenta
(1) o legitima (0).

**Contexto de negocio:** en la simulacion PaySim, un agente fraudulento
toma el control de una cuenta, transfiere (`TRANSFER`) el dinero a otra
cuenta y luego lo retira (`CASH_OUT`) antes de que el sistema reaccione.
El objetivo es **priorizar transacciones sospechosas** para revision,
maximizando la deteccion de fraude (`recall`) sin generar tantos falsos
positivos que el equipo de riesgo no pueda operar (`precision`).

**Reto principal:** desbalance extremo de clases (~0.1-0.3% de
transacciones son fraude) — ver seccion de optimizacion y metricas.

## b. Diagrama de flujo del proyecto

```mermaid
flowchart TD
    subgraph RAW["data/raw/ (fuera del repo, ver .gitignore)"]
        A1[PS_20174392719_1491204439457_log.csv]
    end

    subgraph PREP["1. Preprocesamiento\nnotebooks/1.0-preprocesamiento-datos.ipynb"]
        B1[EDA: balance de clases, tipos de transaccion]
        B2[Feature engineering\nsrc/features.py]
        B3[Split temporal\nstep <= 400 -> referencia\nstep > 400 -> produccion]
    end

    subgraph PROC["data/processed/"]
        C1[reference.csv]
        C2[production.csv]
    end

    subgraph TRAIN["2. Entrenamiento\nnotebooks/2.0-entrenamiento-modelo.ipynb"]
        D0[Train/test split estratificado]
        D1[Balanceo de clases\nReweighing vs. Oversampling\nSesion 8]
        D2[Baseline: Logistic Regression]
        D3[HPO: Random Search\nXGBoost]
        D4[Modelo campeon]
    end

    subgraph MLF["MLflow (local + DagsHub)\nsrc/tracking.py"]
        G1[Params + metricas offline/online]
        G2[Artefactos: modelo, matriz de confusion]
    end

    subgraph ART["app/model/ (servido por la API FastAPI, v2.0.0)"]
        E1[fraud_model.pkl]
    end

    subgraph INTERP["3. Interpretabilidad\nnotebooks/3.0-interpretabilidad.ipynb"]
        H1[Global: SHAP summary, PDP]
        H2[Local: SHAP waterfall, LIME, DiCE]
    end

    subgraph MON["4. Monitoreo\nnotebooks/4.0-monitoreo-drift.ipynb"]
        I1[Data drift / Target drift\nEvidently]
        I2[Performance drift por bloques de step]
    end

    subgraph APP["app/monitoring_app.py"]
        J1[Dashboard Streamlit\ndrift table + semaforo ejecutivo]
    end

    A1 --> B1 --> B2 --> B3
    B3 --> C1
    B3 --> C2
    C1 --> D0 --> D1 --> D2
    D1 --> D3 --> D4
    D4 --> G1 & G2
    D4 --> E1
    C2 --> D4
    D4 --> H1 & H2
    E1 --> I1
    C1 --> I1
    C2 --> I1
    I1 --> I2 --> J1
```

## c. Dataset y diccionario de datos

Dataset **PaySim** — ver diccionario completo y features derivadas en
[`data/README.md`](data/README.md). Resumen:

- ~6.3M transacciones, 744 `step` (30 dias simulados), 5 tipos de
  transaccion (`CASH-IN`, `CASH-OUT`, `DEBIT`, `PAYMENT`, `TRANSFER`).
- Target `isFraud` extremadamente desbalanceado (~0.1-0.3%).
- Split obligatorio del proyecto: `step <= 400` → referencia/entrenamiento;
  `step > 400` → produccion (evaluacion online + monitoreo).

## d. Tecnicas de optimizacion de hiperparametros

Implementadas y comparadas en
[`notebooks/2.0-entrenamiento-modelo.ipynb`](notebooks/2.0-entrenamiento-modelo.ipynb):

| Tecnica | Rol |
|---|---|
| **Random Search** (`RandomizedSearchCV`, Sesion 3) | Busqueda de hiperparametros para `XGBClassifier`; los mejores parametros encontrados entrenan el modelo campeon. |
| `StratifiedKFold` (CV) | Validacion cruzada estratificada durante la optimizacion, para no sesgar por el desbalance. |

### Balanceo de clases (Sesion 8)

El target (`isFraud`) esta fuertemente desbalanceado (~0.1-0.3% positivos).
En vez de usar atajos no vistos en el curso (`scale_pos_weight`,
`class_weight="balanced"`) o librerias externas (`imbalanced-learn`/SMOTE),
se generalizan las dos tecnicas de la Sesion 8 (`mod0_Reweighing.ipynb`,
`mod1_Oversampling.ipynb`) — pensadas ahi para equilibrar un grupo
sensible — al desbalance de la clase objetivo (ver
[`src/balancing.py`](src/balancing.py)):

| Tecnica | Mecanica (igual que en el curso) |
|---|---|
| **Reweighing** | Pesos pasados como `sample_weight` a `.fit()`, inversamente proporcionales a la frecuencia de cada clase. |
| **Oversampling** | Duplicar con reemplazo la clase minoritaria via `sklearn.utils.resample`. |

Ambas se comparan en el notebook (seccion 2.1) con `RandomForestClassifier`
(igual que en la Sesion 8) sobre **5-fold `StratifiedKFold`**, aplicando el
balanceo *dentro* de cada fold de entrenamiento — nunca antes del split —
para no filtrar informacion entre train y validacion (critico para
oversampling: sobremuestrear antes de dividir en folds dejaria copias casi
identicas de una misma fila repartidas entre train y validacion). Se elige
la estrategia con mejor PR-AUC promedio para usarse en el resto del
entrenamiento (baseline + HPO).

## e. Model Card

Ver [`model_card/model_card.md`](model_card/model_card.md) (uso previsto,
limitaciones, consideraciones eticas).

## f. Resultados — metricas offline y online

> **Nota de computo:** la referencia completa (`step <= 400`) tiene
> ~5.79M filas. En el equipo de desarrollo de este proyecto (CPU movil
> de 8 cores, ~14 GB RAM) una sola comparacion de balanceo con 5-fold CV
> sobre ese volumen no termino tras mas de una hora (probable *memory
> thrashing*). Se opto por una **submuestra estratificada de 1.8M filas**
> de referencia (31% del total, misma tasa real de fraude via
> `stratify`), y se recorto moderadamente el espacio de busqueda de
> Random Search (`n_iter=10`, `n_estimators <= 400`) y el balanceo
> (`StratifiedKFold` de 3 en vez de 5, 100 arboles en vez de 200 para esa
> comparacion puntual). La **evaluacion online usa el 100% de produccion**
> (575,590 filas), sin submuestrear. Detalle en
> `notebooks/2.0-entrenamiento-modelo.ipynb` (celda de carga de datos).

**Balanceo de clases** (comparacion 3-fold CV, tasa de fraude real ≈0.077%):

| Estrategia | Precision | Recall | F1 | PR-AUC | ROC-AUC |
|---|---|---|---|---|---|
| Original (sin balanceo) | 1.000 | 0.9946 | 0.9973 | 0.9961 | 0.9982 |
| **Reweighing (elegida)** | 0.9844 | 0.9946 | 0.9894 | **0.9963** | 0.9989 |
| Oversampling | 0.9947 | 0.9946 | 0.9946 | 0.9962 | 0.9988 |

**Hiperparametros** elegidos por Random Search (XGBoost): `n_estimators=200`,
`max_depth=3`, `learning_rate=0.05`, `subsample=0.6`, `colsample_bytree=0.8`,
`min_child_weight=3`.

**Modelo campeon (XGBoost) vs. baseline (Logistic Regression + Reweighing):**

| Metrica | Baseline (offline) | XGBoost Offline (holdout, step ≤ 400) | XGBoost Online (produccion, step > 400) |
|---|---|---|---|
| Accuracy | 0.3397 | 0.99994 | 0.99996 |
| Precision | 0.0012 | 0.9354 | 0.9987 |
| Recall | 0.9892 | 0.9857 | 0.9949 |
| F1 | 0.0023 | 0.9599 | 0.9968 |
| ROC-AUC | 0.7638 | 0.9961 | 0.99997 |
| PR-AUC | 0.0301 | 0.9857 | 0.9990 |
| Log loss | 0.5575 | 0.00048 | 0.00039 |

El baseline (regresion logistica + reweighing) logra recall alto pero
precision inutilizable (~0.1%) — confirma que, bajo un desbalance tan
extremo, un modelo lineal simple no alcanza; XGBoost + HPO + balanceo
es lo que hace viable el caso de uso. **PR-AUC** es la metrica principal
(mas informativa que accuracy/ROC-AUC bajo clases tan desbalanceadas); el
desempeno **mejora** de offline a online (0.986 → 0.999 PR-AUC), pese a
que produccion tiene una tasa de fraude ~8x mayor que referencia (ver
seccion j) — el patron de fraude en si no cambio, solo su frecuencia.

## g. Interpretabilidad del modelo

Implementada en
[`notebooks/3.0-interpretabilidad.ipynb`](notebooks/3.0-interpretabilidad.ipynb):

- **Global**: SHAP summary plot (bar + beeswarm), Partial Dependence Plots
  de las features mas importantes.
- **Local**: SHAP waterfall para un verdadero positivo y un falso
  positivo, explicacion LIME de contraste, y un **contrafactual
  accionable** con DiCE (cambio minimo para pasar de "fraude" a
  "legitimo").

**Hallazgos (sobre una muestra de 20k filas de referencia):**

- **Features dominantes (SHAP global)**: `errorBalanceOrig`,
  `amountToOldBalanceOrgRatio` y `newbalanceOrig` — consistente con la
  intuicion de negocio del Anexo 1 (inconsistencias de saldo y vaciado de
  cuenta son la senal mas fuerte de fraude).
- **Consistencia SHAP/LIME**: en el caso local analizado (verdadero
  positivo), LIME coincide en que `amountToOldBalanceOrgRatio`,
  `oldbalanceDest`/`newbalanceDest` altos y el tipo de transaccion son los
  factores que mas empujan la prediccion hacia "fraude" — mismo grupo de
  features que destaca SHAP a nivel global.
- **Contrafactual (DiCE)**: para una transaccion `CASH_OUT` marcada como
  fraude, el cambio minimo que la voltea a "legitima" es alterar
  sustancialmente `errorBalanceOrig` (la inconsistencia de saldo) y, en
  dos de tres contrafactuales, cambiar el tipo de transaccion a
  `CASH_IN`/`TRANSFER` — refuerza que el modelo aprendio precisamente el
  patron descrito en el Anexo 1 (toma de cuenta + vaciado via
  `TRANSFER`/`CASH_OUT`), no una correlacion espuria.

## h. Conclusiones

- **Desempeno**: el modelo campeon (XGBoost + Random Search + Reweighing)
  alcanza PR-AUC 0.986 offline y 0.999 online, muy por encima del baseline
  lineal (PR-AUC 0.030) — confirma que, con un desbalance tan extremo
  (~0.08% de fraude), hace falta un modelo no lineal bien afinado, no solo
  balanceo de clases.
- **Drivers del modelo**: consistentes con el negocio — inconsistencias de
  saldo (`errorBalanceOrig`) y vaciado de cuenta
  (`amountToOldBalanceOrgRatio`) dominan tanto a nivel global (SHAP) como
  local (LIME, contrafactuales DiCE), y el contrafactual confirma que el
  modelo aprendio el patron real de fraude del Anexo 1 (toma de cuenta +
  `TRANSFER`/`CASH_OUT`), no una correlacion espuria.
- **Estabilidad en produccion**: **no hay data drift** detectado en las 16
  features de entrada (0/16 con Evidently `DataDriftPreset`) — pero **si
  hay un target drift fuerte**: la tasa de fraude pasa de 0.077%
  (referencia) a 0.649% (produccion), ~8.4x mas alta. Pese a eso, el
  desempeno del modelo se mantiene estable y alto en los 10 bloques de
  tiempo de produccion (PR-AUC entre 0.997 y 1.000, sin tendencia a la
  baja) — el modelo generaliza bien porque el *patron* de fraude no
  cambio, solo su frecuencia.
- **Recomendacion de mantenimiento** (Sesion 10): dado que no hay
  degradacion de desempeno pero si un cambio marcado en la tasa base de
  fraude, la estrategia recomendada por ahora es **monitoreo activo del
  target drift** (alertar si la tasa de fraude o el PR-AUC por bloque de
  tiempo se desvian de los rangos observados) en vez de retraining
  inmediato; un **esquema Champion-Challenger** seria el siguiente paso
  natural si llegara a detectarse degradacion real de PR-AUC/recall.
- **Despliegue (v2.0.0, curso IV)**: el mismo modelo campeon del curso III
  se sirve ahora detras de una API FastAPI contenerizada, con CI/CD
  (GitHub Actions) y monitoreo de aplicacion (Prometheus + Grafana)
  complementando el monitoreo de drift del modelo (Evidently) ya existente
  — la arquitectura queda lista para desplegarse en Render con un solo
  Blueprint (ver secciones [m](#m-diccionario-de-features-para-predict-fastapi)-[o](#o-monitoreo-de-la-aplicacion-prometheus--grafana)).

## i. MLflow — experimentos

**Experimentos publicos en DagsHub:**
https://dagshub.com/jcotakushaka/Proyecto_ML_Engineering_DSRP_III_2026_Fraud_Detection.mlflow/#/experiments/0

Ahi quedan registrados los 3 runs reales del pipeline completo (parametros,
metricas y artefactos):

- `class_balancing_comparison`: metricas de Original vs. Reweighing vs.
  Oversampling (3-fold CV).
- `baseline_logreg`: metricas offline del baseline lineal.
- `champion_xgboost_random_search`: hiperparametros de Random Search,
  metricas offline y online, y el **modelo** (`mlflow.xgboost.log_model`).

Se registraron con [`scripts/log_results_to_mlflow.py`](scripts/log_results_to_mlflow.py)
a partir de los resultados reales ya obtenidos en
`notebooks/2.0-entrenamiento-modelo.ipynb` (evita tener que re-correr el
entrenamiento solo para publicarlos).

Tracking **local** por defecto (SQLite: el backend de archivos plano
`./mlruns` quedo en modo mantenimiento desde MLflow 3.x):

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

El codigo (`src/tracking.py`) lee `MLFLOW_TRACKING_URI` desde el entorno,
por lo que apuntar a un backend remoto como DagsHub solo requiere exportar
variables de entorno, sin tocar el codigo:

```bash
export MLFLOW_TRACKING_URI=https://dagshub.com/<usuario>/<repo>.mlflow
export MLFLOW_TRACKING_USERNAME=<usuario>
export MLFLOW_TRACKING_PASSWORD=<token>
```

## j. Monitoreo y app de drift

- Notebook: [`notebooks/4.0-monitoreo-drift.ipynb`](notebooks/4.0-monitoreo-drift.ipynb)
  — genera reportes HTML de Evidently (`app/reports/`) con data drift,
  target drift y desempeno del modelo; ademas calcula la degradacion de
  metricas por bloques de `step` en produccion.
- App: [`app/monitoring_app.py`](app/monitoring_app.py) — dashboard
  Streamlit inspirado en el
  [tutorial de Evidently AI](https://www.evidentlyai.com/blog/ml-model-monitoring-dashboard-tutorial),
  con tabla de drift por feature (tipo, drift score, test estadistico,
  flag de deteccion), filtro por ventana de `step` y un **semaforo
  ejecutivo** (🟢/🟡/🔴) con el % de features con drift.

**Resultados reales** (referencia 1.8M filas vs. produccion completa,
575,590 filas):

| Chequeo | Resultado |
|---|---|
| Data drift (16 features) | 🟢 **0/16** features con drift (`dataset_drift=False`) |
| Target drift | 🔴 Tasa de fraude 0.077% → 0.649% (**~8.4x**) |
| Performance drift (10 bloques de `step` en produccion) | 🟢 PR-AUC estable entre 0.997-1.000, sin tendencia a la baja |

Ver detalle y graficos en
[`notebooks/4.0-monitoreo-drift.ipynb`](notebooks/4.0-monitoreo-drift.ipynb)
y los reportes HTML en `app/reports/` (generados localmente, no
versionados por tamano — correr el notebook para regenerarlos).

```bash
streamlit run app/monitoring_app.py
```

## k. Estructura del repositorio

```
.
├── README.md
├── LICENSE
├── requirements.txt          # dependencias de notebooks/EDA/interpretabilidad
├── requirements-dev.txt      # + pytest/httpx, para correr tests
├── Dockerfile                # imagen de servicio de la API
├── .dockerignore
├── docker-compose.yml        # api + prometheus + grafana (stack local)
├── render.yaml                # Blueprint de despliegue en Render
├── .github/workflows/ci.yml  # GitHub Actions: tests + build/push Docker Hub
├── .gitignore
├── notebooks/
│   ├── 1.0-preprocesamiento-datos.ipynb
│   ├── 2.0-entrenamiento-modelo.ipynb
│   ├── 3.0-interpretabilidad.ipynb
│   └── 4.0-monitoreo-drift.ipynb
├── data/
│   ├── README.md            # diccionario de datos
│   ├── raw/                 # dataset crudo (gitignored)
│   └── processed/           # reference.csv, production.csv (.csv versionados si el tamano lo permite)
├── app/
│   ├── main.py               # API FastAPI (/predict, /health, /metrics)
│   ├── schemas.py             # Pydantic: request/response de /predict
│   ├── model_service.py        # carga del modelo + feature engineering en inferencia
│   ├── metrics.py               # metricas Prometheus de negocio
│   ├── requirements.txt          # dependencias de runtime de la API (imagen Docker)
│   ├── model/fraud_model.pkl      # modelo campeon serializado (servido por la API)
│   ├── monitoring_app.py          # dashboard Streamlit de monitoreo (drift, curso III)
│   └── reports/                   # reportes HTML de Evidently
├── monitoring/
│   ├── prometheus/prometheus.yml
│   └── grafana/                   # datasource + dashboard provisionados
├── tests/test_api.py          # smoke tests de la API (pytest)
├── src/                     # codigo reutilizable (config, features, metricas, mlflow)
├── model_card/model_card.md
├── reports/                 # figuras (SHAP, matriz de confusion, etc.)
└── mlflow.db                # tracking local de MLflow, SQLite (gitignored)
```

## l. Estrategia de Git

Se sigue **[GitHub Flow](https://docs.github.com/es/get-started/using-github/github-flow)**
simplificado a dos ramas largas (para alinear con el requisito del
proyecto de tener `main` y `development`):

- **`main`**: siempre desplegable / version estable. Solo recibe merges
  desde `development` al cerrar un hito (p.ej. un release).
- **`development`**: rama de integracion. Las features se desarrollan en
  ramas `feature/<nombre>` y se integran via **Pull Request** hacia
  `development` (revision + merge, nunca push directo a `main`).
- **Releases**: se etiquetan en `main` siguiendo
  [SemVer](https://semver.org/lang/es/) (`v1.0.0` para la entrega final del
  curso III), con notas de release en GitHub.

Flujo tipico:

```
feature/xxx  --PR-->  development  --PR/merge-->  main  --tag-->  vX.Y.Z
```

## m. Diccionario de features para `/predict` (FastAPI)

La API (`app/main.py`) expone `POST /predict`: recibe los campos **crudos**
de una transaccion (los mismos del dataset original, sin que el cliente
tenga que calcular nada), aplica internamente la misma logica de
`src/features.py` usada en entrenamiento, y responde con la probabilidad de
fraude. Las docs interactivas (`/docs`) sirven como diccionario vivo; esta
tabla es el resumen:

**Request — `POST /predict`** (`app/schemas.py::TransactionRequest`)

| Campo | Tipo | Obligatorio | Descripcion |
|---|---|---|---|
| `step` | int (≥1) | si | Unidad de tiempo de la simulacion (1 step = 1 hora). |
| `type` | enum | si | `CASH-IN`, `CASH-OUT`, `DEBIT`, `PAYMENT` o `TRANSFER`. |
| `amount` | float (≥0) | si | Monto de la transaccion. |
| `nameOrig` | string | si | Cliente que origina la transaccion. |
| `oldbalanceOrg` | float (≥0) | si | Saldo del originador antes de la transaccion. |
| `newbalanceOrig` | float (≥0) | si | Saldo del originador despues de la transaccion. |
| `nameDest` | string | si | Cliente/merchant destinatario (prefijo `M` = merchant). |
| `oldbalanceDest` | float (≥0) | no (default 0) | Saldo del destinatario antes (no reportado para merchants). |
| `newbalanceDest` | float (≥0) | no (default 0) | Saldo del destinatario despues (no reportado para merchants). |

**Features derivadas** que calcula internamente el servicio antes de llamar
al modelo (ver detalle y motivacion en [`data/README.md`](data/README.md)):
`errorBalanceOrig`, `errorBalanceDest`, `amountToOldBalanceOrgRatio`,
`origAccountEmptied`, `isDestMerchant`, `destBalanceUnknown`, y el one-hot de
`type` (`type_CASH_IN`, `type_CASH_OUT`, `type_DEBIT`, `type_PAYMENT`,
`type_TRANSFER`) — 16 features en total, mismas y mismo orden que
entrenamiento (`app/model/fraud_model.pkl` guarda la lista exacta).

**Response — `200 OK`** (`app/schemas.py::PredictionResponse`)

| Campo | Tipo | Descripcion |
|---|---|---|
| `is_fraud` | bool | Prediccion binaria (umbral 0.5 sobre `fraud_probability`). |
| `fraud_probability` | float [0,1] | Probabilidad estimada de fraude. |
| `model_version` | string | Version del entregable que sirvio la prediccion. |
| `derived_features` | object | Subconjunto de features derivadas, para explicabilidad basica del resultado. |

**Ejemplo real** (verificado con `fastapi.testclient.TestClient` contra el
modelo campeon real cargado desde `app/model/fraud_model.pkl` — equivalente
a correr `uvicorn`/el contenedor; ver `tests/test_api.py`):

```bash
curl -s -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "step": 401, "type": "TRANSFER", "amount": 181.0,
    "nameOrig": "C1231006815", "oldbalanceOrg": 181.0, "newbalanceOrig": 0.0,
    "nameDest": "C1666544295", "oldbalanceDest": 0.0, "newbalanceDest": 0.0
  }'
```

```json
{
  "is_fraud": true,
  "fraud_probability": 0.9997921586036682,
  "model_version": "2.0.0",
  "derived_features": {
    "errorBalanceOrig": 0.0,
    "errorBalanceDest": 181.0,
    "amountToOldBalanceOrgRatio": 0.9999999944751382,
    "origAccountEmptied": 1,
    "isDestMerchant": 0
  }
}
```

## n. Arquitectura y stack tecnologico de despliegue

```mermaid
flowchart LR
    subgraph DEV["Desarrollo"]
        A[Feature branch] -->|PR| B[development]
        B -->|PR / merge| C[main]
    end

    subgraph CI["GitHub Actions (.github/workflows/ci.yml)"]
        D[pytest\ntests/test_api.py]
        E[docker build]
        F[push a Docker Hub]
    end

    subgraph DEPLOY["Despliegue"]
        G[Render\nBlueprint render.yaml\nbuild Dockerfile + webhook]
        H[Contenedor FastAPI\napp/main.py + app/model/fraud_model.pkl]
    end

    subgraph MON["Monitoreo de aplicacion"]
        I[/metrics\nprometheus_client/]
        J[Prometheus\nscrape 5s]
        K[Grafana\ndashboard provisionado]
    end

    subgraph MLOPS["MLOps (curso III, sin cambios)"]
        L[MLflow / DagsHub\nexperimentos + modelo]
        M[Evidently\ndrift reports]
    end

    C --> D --> E --> F
    C -->|webhook Render| G --> H
    H --> I --> J --> K
    H -.-> L
    H -.-> M
```

| Capa | Herramienta | Rol |
|---|---|---|
| Control de versiones | **GitHub** (GitHub Flow: `feature/*` → PR → `development` → PR → `main`, tags SemVer) | Ver seccion [l](#l-estrategia-de-git). |
| Serving / API | **FastAPI** (`app/main.py`) | Expone `/predict`, `/health`, `/metrics`; `/docs` autogenerado. |
| Contenerizacion | **Docker** (`Dockerfile`, imagen `python:3.11-slim`) | Empaqueta `src/` + `app/` (incluye el `.pkl` del modelo campeon en `app/model/`). |
| Registro de imagenes | **Docker Hub** | Publicado por CI/CD en cada push a `main`. |
| CI/CD | **GitHub Actions** (`.github/workflows/ci.yml`) | Job `test` (pytest) en cada push/PR; job `docker` (build + push) solo en `main`. Disparado por el webhook nativo de GitHub. |
| Infra como codigo / despliegue | **Render Blueprint** (`render.yaml`) | Build directo del `Dockerfile` del repo; redeploy automatico via el webhook propio de Render en cada push a `main`. |
| Metricas de aplicacion | **Prometheus** (`prometheus_client`, `prometheus-fastapi-instrumentator`) | `prediction_requests_total`, `fraud_predictions_total{predicted_class}`, `prediction_latency_seconds`, mas metricas HTTP estandar. |
| Visualizacion de metricas | **Grafana** (dashboard provisionado en `monitoring/grafana/`) | Ver seccion [o](#o-monitoreo-de-la-aplicacion-prometheus--grafana). |
| Metricas de modelo / drift | **Evidently** (`notebooks/4.0-monitoreo-drift.ipynb`, `app/reports/`) | Sin cambios respecto al curso III (seccion [j](#j-monitoreo-y-app-de-drift)). |
| Experiment tracking | **MLflow + DagsHub** | Sin cambios (seccion [i](#i-mlflow--experimentos)). |

**Link de despliegue productivo (Render):**
https://fraud-detection-api-0jhz.onrender.com — Docs interactivas:
https://fraud-detection-api-0jhz.onrender.com/docs

Verificado en vivo (`curl` real contra el deploy):

```bash
curl https://fraud-detection-api-0jhz.onrender.com/health
# {"status":"ok"}

curl -X POST https://fraud-detection-api-0jhz.onrender.com/predict \
  -H "Content-Type: application/json" \
  -d '{"step":401,"type":"TRANSFER","amount":181.0,"nameOrig":"C1231006815",
       "oldbalanceOrg":181.0,"newbalanceOrig":0.0,"nameDest":"C1666544295",
       "oldbalanceDest":0.0,"newbalanceDest":0.0}'
# {"is_fraud":true,"fraud_probability":0.9997921586036682,"model_version":"2.0.0",...}
```

> Nota: plan *Free* de Render — el servicio se "duerme" tras ~15 min sin
> trafico; la primera request tras eso puede tardar 30-60s en responder
> (cold start), no es un error.

## o. Monitoreo de la aplicacion (Prometheus + Grafana)

Stack local reproducible con `docker-compose.yml` (`api` + `prometheus` +
`grafana`, con datasource y dashboard **provisionados por archivo**, sin
pasos manuales en la UI):

```bash
docker compose up --build
```

- API: http://localhost:8000 (`/docs`, `/predict`, `/metrics`)
- Prometheus: http://localhost:9090
- Grafana: http://localhost:3000 (anonimo con rol *Viewer* habilitado para
  esta demo local; dashboard **"Fraud Detection API — Metricas"**
  precargado desde `monitoring/grafana/dashboards/fraud_api_dashboard.json`)

Dashboard (`monitoring/grafana/`) con 6 paneles: predicciones totales,
predicciones de fraude, % de fraude (gauge con umbrales), latencia p95 de
inferencia, requests/s y predicciones por clase en el tiempo — mismas
metricas expuestas en `/metrics` (`app/metrics.py`).

**✅ Verificado en vivo** con `docker compose up --build` (API + Prometheus
+ Grafana, los 3 contenedores healthy) y trafico real contra `/predict`
(5 transacciones legitimas tipo `PAYMENT` + 3 que vacian la cuenta via
`TRANSFER`):

```bash
curl -s 'http://localhost:9090/api/v1/query?query=prediction_requests_total'
# {"status":"success","data":{"resultType":"vector","result":[{"metric":{...},"value":[..., "8"]}]}}

curl -s 'http://localhost:9090/api/v1/query?query=fraud_predictions_total'
# predicted_class="legit" -> 5
# predicted_class="fraud" -> 3

curl -s 'http://localhost:9090/api/v1/query?query=sum(fraud_predictions_total{predicted_class="fraud"})/sum(prediction_requests_total)'
# 0.375  (3/8, coincide con el trafico de prueba enviado)
```

Latencia de inferencia real (`prediction_latency_seconds_sum /
prediction_latency_seconds_count` = `1.87s / 8` ≈ **0.23s promedio** por
prediccion, con solo 8 muestras — dominada por la carga en frio del modelo
en la primera llamada; `histogram_quantile` para p95 necesita mas trafico
acumulado en ventana de 5 min para no devolver `NaN`).

Grafana (`http://localhost:3000`, API verificada con `curl -u admin:admin`)
confirma el **datasource** `Prometheus` (`http://prometheus:9090`,
`isDefault: true`) y el **dashboard** provisionado
`Fraud Detection API — Metricas` (`uid: fraud-api-metrics`) con sus 6
paneles (`Predicciones totales`, `Predicciones de fraude`,
`% predicciones de fraude`, `Latencia de inferencia p95 (s)`, `Requests de
prediccion por segundo`, `Predicciones por clase`) cargados correctamente
desde `monitoring/grafana/`, sin pasos manuales.

> Nota: la primera vez que se levanta el stack en una maquina nueva,
> Grafana corre sus migraciones de base de datos (SQLite) y puede tardar
> varios minutos en responder en `/api/health` — es normal, no significa
> que algo falle.

## Como reproducir

```bash
# 1. Clonar y crear entorno
git clone https://github.com/macho9099/Proyecto_ML_Engineering_DSRP_III_2026_Fraud_Detection.git
cd Proyecto_ML_Engineering_DSRP_III_2026_Fraud_Detection
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 2. Descargar el dataset PaySim desde Kaggle (https://www.kaggle.com/datasets/ealaxi/paysim1)
#    y colocarlo en:
mkdir -p data/raw
# data/raw/PS_20174392719_1491204439457_log.csv

# 3. (Opcional) Apuntar a una ruta distinta del CSV
export RAW_DATA_PATH=/ruta/a/tu/archivo.csv   # Windows: set RAW_DATA_PATH=...

# 4. Ejecutar los notebooks en orden
jupyter lab notebooks/

# 5. Ver experimentos de MLflow
mlflow ui --backend-store-uri sqlite:///mlflow.db

# 6. Levantar la app de monitoreo de drift (curso III)
streamlit run app/monitoring_app.py
```

### API de prediccion + monitoreo (curso IV)

```bash
# 7. Correr los tests de la API
pip install -r requirements-dev.txt
pytest

# 8. Levantar la API sola (sin Docker), para desarrollo
uvicorn app.main:app --reload
# -> http://localhost:8000/docs

# 9. Build + run de la imagen Docker de la API
docker build -t fraud-api:local .
docker run --rm -p 8000:8000 fraud-api:local

# 10. Stack completo: API + Prometheus + Grafana
docker compose up --build
# -> API:        http://localhost:8000
# -> Prometheus: http://localhost:9090
# -> Grafana:    http://localhost:3000 (dashboard precargado)
```

### Despliegue en Render

1. Crear cuenta / iniciar sesion en [render.com](https://render.com) y
   conectarla a GitHub.
2. **New +** → **Blueprint** → seleccionar este repositorio (Render lee
   `render.yaml` automaticamente).
3. Render construye la imagen con el `Dockerfile` de la raiz y expone el
   servicio; cada push a `main` dispara un redeploy automatico (webhook
   propio de Render, sin tocar GitHub Actions).
4. Cargar en GitHub (**Settings → Secrets and variables → Actions**) los
   secrets `DOCKERHUB_USERNAME` y `DOCKERHUB_TOKEN` (cuenta propia de Docker
   Hub) para que el job `docker` del workflow de CI/CD pueda publicar la
   imagen.
5. Pegar la URL publica resultante en la seccion
   [n](#n-arquitectura-y-stack-tecnologico-de-despliegue) de este README.

> ✅ **Desplegado**: https://fraud-detection-api-0jhz.onrender.com
> (`/docs`, `/health`, `/predict`, `/metrics` verificados en vivo).
