# 도구 사용법

[README](../README.md)의 [3장](../README.md#3-시스템-구성)과 [6장](../README.md#6-검증-체계)에서 소개한 도구의 옵션과 출력 형식을 적은 문서다. 방법은 [method.md](method.md), 버전별 결과는 [experiment-log.md](experiment-log.md)에 있다.

`data/`(커밋하지 않음)에는 공식 `train.csv`와 `vessel_catalog.csv`가 있어야 한다.

## 제출물 `submit/`

`submit/`은 `submit.zip`에 그대로 들어가는 내용이다 (`script.py`, `requirements.txt`, `model/`). `submit/model/vlib.py`에 정규화, 후보 검색, 쌍(pair) 특징이 모두 들어 있고, 학습과 추론이 같은 코드를 쓴다.

## 학습과 교차검증 `tools/train.py`

`tools/train.py`는 그룹 교차검증(`--cv --split-seeds 1 2 3`)을 돌리고 최종 랭커를 학습한다 (`--final`). 최종 학습은 `submit/model/ranker_*.txt`, `views.json`, `tables.json`, 그리고 랭커를 학습할 때 쓴 검색 설정을 담은 `settings.json`을 쓴다. `script.py`가 이 설정을 적용하므로 변형 모델들이 하나의 `vlib.py`를 공유한다.

`--max-folds 1`을 주면 첫 폴드만 돌린다 (약 15-20분). 손상 사본으로 학습한 모델끼리는 train 행으로 재면 같은 행의 사본을 본 쪽이 좋아 보이므로, 이렇게 한 폴드 CV로 비교한다.

스트레스 모드와 학습 사본 옵션은 [method.md의 3장](method.md#3-스트레스-검증)에 있다.

## 묶기와 사전 실행 `tools/package.py`

`tools/package.py --name vN --smoke`는 `dist/submit_vN.zip`을 만들고, 가짜 서버 폴더에서 여덟 번 실행해 본다. 업로드할 파일명은 `.zip`까지 30자 이하여야 하므로, 더 긴 이름은 거부한다(`tools/probe.py`도 같음).

`--model-dir`를 주면 `submit/model` 대신 그 폴더의 학습 결과(랭커, 표, 설정)를 묶는다. `tools/train.py --final --model-dir work/models/vN`과 함께 쓰면 변형 여러 개를 동시에 학습할 수 있다.

1. 그대로 실행한다. train에 있는 호출부호는 조회로 바로 답한다.
2. 처음 보는 호출부호로 바꿔 실행한다. 모든 행이 랭커를 거친다.
3. 이름이 비었거나 숫자뿐이고 톤수가 잘못된 행으로 실행한다. 실행이 멈추면 안 된다.
4. 한글 이름을 분해형 유니코드(NFD)로 바꿔 실행한다. `script.py`가 맨 먼저 다시 조합하므로 한글로 매칭돼야 한다.
5. 한글 이름 200개에 자모 단위 오타 2개를 넣어 실행한다 (그ᅳ랜드처럼 조합되지 않는 자모가 남음). 실행이 멈추면 안 되고, `JAMO_KEYS`가 켜져 있으면 점수가 높게 유지돼야 한다.
6. 라틴 이름 200개를 한글 자판 상태로 친 것처럼 바꿔 실행한다 (GLOVIS SUN -> 히ㅐ퍈 녀ㅜ). 실행이 멈추면 안 되고, `IME_DECODE`가 켜져 있으면 점수가 높게 유지돼야 한다.
7. 한글 이름 200개를 영문 자판 상태로 친 것처럼 바꿔 실행한다 (글로비스 선 -> RMFFHQLTM TJS). 이 행들은 라틴 가중치로 채점되고, `IME_ENCODE`가 켜져 있으면 점수가 높게 유지돼야 한다.
8. 라틴 이름 300개에 한글 표지를 붙여 실행한다 (GLOVIS SUN호, 엠브이 GLOVIS SUN, (GLOVIS SUN) 선박). 이 행들은 한글 행으로 채점되고, 실행이 멈추면 안 된다. `MIXED_LATIN`이 켜져 있으면 앞의 두 형태는 라틴 랭커가 읽는다.

## 진단 제출 `tools/probe.py`

`tools/probe.py`는 제출 zip을 진단용 제출로 바꾼다. 지정한 행 외에는 절대 정답이 아닌 더미 선박을 예측한다.

| 모드 | 하는 일 |
|---|---|
| `latin_only` | 비한글 행의 예측만 남기므로 Public 점수가 0.3 x 비한글 정확도가 된다. 원래 zip의 점수와 함께 보면 한글 정확도도 나온다. |
| `lookup_only` | train 호출부호로 결정되는 행만 남긴다. |
| `hangul_sure` / `latin_sure` | 1위와 2위 점수 차가 `--gap`보다 작은 행에 더미를 준다. 원래 점수에서 줄어든 만큼이 랭커가 확신하지 못한 정답 행의 수다. |
| `latin_nameonly` / `hangul_nameonly` | 비한글 / 한글 행의 톤수, 선종, 국적을 지우고 예측한다. |
| `latin_exact` | 이름이 카탈로그 이름과 정확히 같고 예측도 그 이름을 가진 라틴 행만 남긴다 (train 라틴 행의 65%이고 모두 정답). 평가 행 중 train처럼 생긴 행의 수를 센다. |
| `hangul_tonexact` / `latin_tonexact` | 기록된 톤수가 예측 선박의 톤수와 정확히 같은 행만 남긴다 (train 한글 행의 71%). |
| `tonexact_exact` | 한글 행은 `hangul_tonexact`, 나머지 행은 `latin_exact`로 걸러, 제출 하나로 두 수를 함께 센다. |
| `rank2` | 랭커를 거친 모든 행에 2순위 후보를 준다 (후보가 하나면 더미). 1순위가 틀린 행 중 정답이 2순위였던 행의 수를 한글과 라틴으로 나눠 센다. 많으면 순위 문제, 적으면 후보 검색이나 정보 부족 문제다. |
| `notonnage_fix` | 모든 행을 두 톤수 칸을 지우고 한 번 더 예측해, 원래 예측과 다른 행에만 그 예측을 남기고 나머지는 더미를 준다. 기록된 톤수를 지우면 고쳐지는 오답의 수를 한글과 라틴으로 나눠 센다 (많으면 기록된 톤수가 랭커를 잘못 이끄는 것이다). |
| `hangul_tonexact_only` | `hangul_tonexact`와 같지만 라틴 행은 모두 더미이므로, 별칭 없이 한 수만 나온다. |
| `hangul_nodouble` | 이름에 같은 음절이 연달아 있는(흥흥아영) 한글 행과 모든 라틴 행에 더미를 준다. 원래 zip의 한글 정답 수에서 이 수를 빼면, 연달은 음절이 있는 행 중 맞힌 수다 (train은 약 200개 중 1개). |
| `nameonly_tonfix` | 한글 행은 이름만으로 예측하고(`hangul_nameonly`), 라틴 행은 `notonnage_fix`처럼 센다. 한글 수는 평가 한글 이름이 train만큼 읽히는지 보여 준다 (깨끗한 train 한글 행에서 v10n은 이름만으로 0.985). |
| `nolookup` | 진단이 아니라 모델 변형이다. train 호출부호를 무시하고 모든 행을 랭커로 예측한다. |

## 손상 지문 `tools/fingerprint.py`

`tools/fingerprint.py ZIP --modes clean jgen3 lgen4+u15`는 완성된 제출 zip을 손상시킨 train 행(처음 보는 호출부호)으로 돌려, Public probe가 재는 값과 같은 형태로 보고한다. 보고하는 값은 정확도, 오답 중 정답이 2순위였던 비율(`rank2`), 정답이 후보에 있는 비율, 정답 중 기록된 톤수가 정확히 같은 비율(`tonexact`)이다. 손상 종류마다 이 지문을 Public 값과 비교한다. 랭커가 학습한 행이므로 손상 사본으로 학습한 모델은 실제보다 좋아 보인다.

## 언어 모델 도구

언어 모델 도구는 GPU와 Hugging Face 캐시가 있는 컴퓨터(노트북)에서 돌린다. 모델 가중치와 train에서 뽑은 few-shot 예시는 커밋하지 않는다.

- `tools/build_lm_shots.py`는 train 기록 10개의 한글 이름과 카탈로그 이름을 `submit/model/lm_shots.json`에 쓴다 (코드에는 sample id만 있음).
- `tools/lm_read.py --model Qwen/Qwen2.5-1.5B-Instruct --names lm/lm_names.csv --out lm/out_x.csv`는 이름 파일을 제출용 읽기 모듈(`submit/model/lmread.py`)로 한 줄씩 읽는다. `--prompt sound`는 소리만, `meaning`(기본)은 뜻을 옮긴 이름도 있다고 알려 준다.
- `tools/lm_eval.py`는 읽은 영문을 제출 zip의 라틴 랭커로 맞혀 한글 파이프라인과 비교하고, `LM_MARGIN` 규칙별 정확도와 추천 설정(RECOMMEND 줄)을 출력한다. 평가 행은 train의 한글 선박 382척(깨끗한 것과 손상 3종; 랭커가 학습한 선박이라 한글 파이프라인이 좋아 보임), train에 없는 선박 160척의 손으로 쓴 한글 이름(깨끗한 것과 손상), `--extra`로 준 행(번역식 이름 등)이다.
- `tools/package_lm.py --base submit_v15m.zip --model ... --name v16q --data open_data`는 기존 zip에 이 저장소의 코드, few-shot 예시, 모델 파일(`model/lm/`)을 넣고 `LM_READ`를 켠 zip을 만든다. train 행으로 한 번 돌리고, 순서를 뒤집은 절반만 다시 돌려 행마다 예측이 같은지 확인한다.
