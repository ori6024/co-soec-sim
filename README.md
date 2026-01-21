# SOEC 共電解（H2O-CO2）シミュレータ（Streamlit）with 熱収支（Tin=120℃）

## ファイル
- app.py
- requirements.txt
- README.md

## ローカル実行
```bash
pip install -r requirements.txt
streamlit run app.py
```

## できること（レベル1）
- 共電解：H2O→H2, CO2→CO（電流から Faraday 則）
- RWGS 等を含む燃料極ガスの平衡（Cantera）
- OCV（化学ポテンシャル）、V = OCV + j·ASR（一定ASR）
- dry/wet ガス組成、H2/CO
- 熱収支（等温）：
  - 入口 Tin（既定 120℃）からセル温度 T への予熱負荷 Q_preheat
  - 等温維持に必要な外部熱 Q_req_total（吸熱/発熱判定）

## Streamlit Community Cloud
GitHub に push して Streamlit Cloud で `app.py` を指定して起動してください。
