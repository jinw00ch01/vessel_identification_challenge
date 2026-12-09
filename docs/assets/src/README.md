# README 그림을 다시 만드는 방법

`docs/assets/`의 그림 17장은 이 폴더의 스크립트로 만들었다. 그림에 들어가는 숫자는 집계값뿐이고, 대회 데이터의 기록이나 선박 이름은 쓰지 않는다. 표와 카드에 나오는 예시 이름은 문서에서 설명용으로 써 온 것들이다.

| 그림 | 만드는 것 | 입력 |
|---|---|---|
| `public-score-timeline`, `public-breakdown`, `train-vs-public`, `stress-matrix`, `feature-families`, `lm-read-eval`, `data-profile` | `make_charts.py` | `figure_data.json` |
| `phonetic-keys`, `fallback-readers`, `probe-decoding` | `make_cards.py` 다음 `render.js` | `submit/model/vlib.py`의 함수 출력 |
| `terminal-*` | `make_cards.py` 다음 `render.js` | `logs/*.log` |
| `system-architecture`, `inference-flow` | `render.js` | `diagrams/*.mmd` |

## 순서

```bash
# 1. 제출 zip 여러 개를 같은 손상 행으로 돌린다 (data/와 zip이 있어야 함, 수십 분)
python docs/assets/src/stress_matrix.py . <zip 폴더> work/stress --zips v1 v3 v6 v8 v10n v15m

# 2. 숫자를 한 파일로 모은다. --model은 풀어 놓은 제출 zip의 model/ 폴더
python docs/assets/src/build_figure_data.py --repo . --model work/v15m/model \
    --stress work/stress/stress_matrix.csv --stress-date 2026-12-09 \
    --out docs/assets/src/figure_data.json

# 3. 그래프
pip install matplotlib
python docs/assets/src/make_charts.py docs/assets/src/figure_data.json docs/assets

# 4. 표, 실행 화면, 구성도 (Node와 Playwright 필요)
python docs/assets/src/make_cards.py --model work/v15m/model \
    --logs docs/assets/src/logs --out docs/assets/src/cards
cd docs/assets/src
npm install mermaid@11 @fontsource/noto-sans-kr @fontsource/jetbrains-mono
node render.js ../
```

## 알아 둘 것

- `figure_data.json`의 Public 점수와 probe 정답 수는 [실험 기록](../../experiment-log.md)에서 옮긴 값이다. `build_figure_data.py`는 정답 수로 점수를 다시 계산해 리더보드 점수와 같은지 확인한다. v16k는 점수가 소수 다섯 자리까지만 남아 있어 그 자리까지만 맞춰 보고, 정답 수는 라틴 예측이 v15m과 같다고 놓고 푼 값이다.
- `stress_matrix.py`는 손상시킨 행을 `stress_rows.csv`로 쓴다. train 기록이 들어 있으므로 커밋하지 않는다(`*.csv`는 `.gitignore`에 있다).
- 스트레스 값은 랭커가 학습한 선박으로 잰 것이라 실제보다 높다. 버전끼리 비교하는 데만 쓴다.
- `logs/`의 `cv-onefold`, `smoke`, `fingerprint`는 2026-12-09에 평가 서버와 같은 패키지 버전으로 다시 돌린 출력이고, `lm-eval`과 `package-lm`은 2026-10-27 노트북에서 남긴 출력이다. 각 파일의 첫 줄(`# ...`)은 그림 제목이다.
- 그림의 글자는 영어다. 포트폴리오 사이트가 네 언어에서 같은 그림을 쓰기 때문이다. 한글은 데이터 자체가 한글인 곳에만 있다.
