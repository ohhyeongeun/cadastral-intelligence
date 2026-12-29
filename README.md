# Cadastral Intelligence (AI 기반 지적 불일치 탐지 시스템)

> **Cognitive Resource Economics Research Program — Project 03**  
> 공적 장부(연속지적도·건축물대장·토지이용계획)와 실제 토지 이용(항공/위성영상·nDSM)의 불일치를 자동 탐지하고, **영상-지적도 위치 오차**를 분리·보정해 **현장조사 우선순위 후보**를 도출하는 공간정보 AI 프로토타입 및 QGIS 플러그인.

## 1. 연구 배경 및 핵심 기여

연속지적도와 항공·위성영상 사이에는 도면 제작 축척과 정사보정 과정에서 발생하는 **계통적 위치 오차(systematic positional shift)**가 존재합니다. 이를 보정하지 않고 단순 중첩(Naive Overlay)으로 건축물 경계 침범을 탐지하면, 정상 건축물이 대거 오탐(False Positive)되어 현장조사 행정력이 낭비됩니다.

| 탐지 대상 | 분석 방법 | 구현 모듈 |
| --- | --- | --- |
| 1. 지목과 실제 이용의 불일치 | NDVI·NDBI·불투수면 비율 분류 | `src/detectors.py` |
| 2. 건축물과 필지 경계 중첩 | 정합 보정 후 폴리곤 차집합 공간 연산 | `src/geometry.py`, `src/detectors.py` |
| 3. 미등록 건축물 의심 사례 | 영상 탐지 건물 vs 건축물대장 IoU + nDSM 높이 필터 | `src/detectors.py` |
| 4. 농지 이용 변화 (T1→T2) | 다중시기 NDVI 급락 및 불투수면 증가 시계열 분석 | `src/detectors.py` |
| 5. 지적도 위치 오차 진단 | 매칭 건축물 도심 변위 중앙값(Median) 정합 추정 | `src/registration.py` |

## 2. 주요 실험 결과 (60필지 청주권 도농복합 벤치마크)

- **위치 오차 추정 정밀도** (주입 오차: $\Delta x = +1.45\text{ m}, \Delta y = -0.95\text{ m}, \sigma = 0.18\text{ m}$):
  - 추정치: **$\hat{\Delta x} = +1.5438\text{ m}, \hat{\Delta y} = -0.9807\text{ m}$** (크기 $1.829\text{ m}$, 1/1200 공차 $0.60\text{ m}$ 초과 판정)
  - 추정 절대오차: **동서 $9.4\text{ cm}$, 남북 $3.1\text{ cm}$** (매칭 21쌍 Inlier RMSE $0.237\text{ m}$)

| 탐지 모듈 | TP | FP | FN | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 지목-현황 불일치 | 10 | 0 | 0 | 1.000 | 1.000 | 1.000 |
| 경계 침범 (Naive, 미보정) | 6 | 1 | 0 | 0.857 | 1.000 | 0.923 |
| **경계 침범 (위치 오차 보정 후)** | **6** | **0** | **0** | **1.000** | **1.000** | **1.000** |
| 미등록 건축물 의심 | 7 | 0 | 0 | 1.000 | 1.000 | 1.000 |
| 농지 이용 변화 (T1→T2) | 6 | 0 | 0 | 1.000 | 1.000 | 1.000 |

## 3. 재현 방법 및 QGIS 연동

```bash
PYTHONPATH=. python3 src/evaluate.py
PYTHONPATH=. python3 src/plot_figures.py
PYTHONPATH=. pytest -v
```

- **QGIS 3 플러그인**: `qgis_plugin/cadastral_intelligence_algorithm.py`를 QGIS `Processing Toolbox → Scripts → Add Script to Toolbox`로 등록해 연속지적도·건축물대장·영상 탐지 레이어에서 바로 실행할 수 있습니다.

## License

- Code: MIT License / Paper & Dataset: CC-BY-4.0
