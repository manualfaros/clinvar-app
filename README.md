# ClinVar EDA y App Streamlit

Este repositorio contiene:
- Un **notebook de EDA** (`notebooks/EDA_ClinVar_conflicting.ipynb`) para explorar datos de ClinVar.
- Una **app interactiva en Streamlit** (`app/clinvar_streamlit_full_nodate.py`) que permite:
  - Filtrar variantes
  - Visualizar distribución de clases clínicas
  - Analizar heterogeneidad por gen
  - Evaluar concordancia con predictores
  - Explorar variantes por gen

## Uso local

Clona el repo e instala dependencias:

```bash
git clone https://github.com/TU_USUARIO/clinvar-app.git
cd clinvar-app/app
pip install -r requirements.txt
