# 선박 식별 챌린지: 입출항 기록을 선박 카탈로그에 맞추는 검색·랭킹 파이프라인

![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![LightGBM LambdaRank](https://img.shields.io/badge/LightGBM-LambdaRank-9ACD32)
![RapidFuzz](https://img.shields.io/badge/RapidFuzz-3.14-4B8BBE)
![pandas](https://img.shields.io/badge/pandas-2.0-150458?logo=pandas&logoColor=white)
![Transformers](https://img.shields.io/badge/Transformers-LM__READ-FFD21E?logo=huggingface&logoColor=black)
![DACON 236771](https://img.shields.io/badge/DACON-236771-0D47A1)

> 표기가 제각각인 항만 입출항 기록 한 줄을 받아, 선박 78,595척이 실린 표준 제원 카탈로그에서 같은 선박의 `vessel_id` 하나를 고른다.
> 후보 검색과 LambdaRank 랭킹을 나눠 만들었고, 리더보드 점수를 한글·라틴 정답 수로 푸는 진단 제출로 평가 데이터의 모양을 재 가며 Public 점수를 0.7947에서 0.9140으로 올렸다.

개인 참가 · DACON 「항만 문제해결을 위한 AI 기술 공모전」 온라인 예선 (대회 236771) · 2026년 10월 · 코드 제출 평가

**바로 가기** · [방법 상세](docs/method.md) · [실험 기록](docs/experiment-log.md) · [도구 사용법](docs/tools.md) · [그림을 다시 만드는 방법](docs/assets/src/README.md)

<p align="center">
  <img src="docs/assets/public-score-timeline.png" alt="채점된 제출 15개의 Public 점수를 제출 순서대로 이은 꺾은선 그래프. v1 0.7947에서 시작해 v4에서 0.7695로 떨어졌다가 v6 0.8204, v10n 0.8931, v15m 0.8943을 거쳐 마지막 제출 v16k에서 0.9140으로 가장 높다" width="900"><br>
  <sub>채점된 제출 15개의 Public 점수. 톤수를 믿지 않게 학습한 v4에서 떨어졌고, 손상 사본으로 학습하고 후보 검색을 넓힌 v10n에서 가장 크게 올랐다. 언어 모델 읽기를 켠 마지막 제출 v16k가 가장 높다.</sub>
</p>

---

## 목차

1. [프로젝트 개요](#1-프로젝트-개요)
2. [해결한 문제](#2-해결한-문제)
3. [시스템 구성](#3-시스템-구성)
4. [추론 흐름](#4-추론-흐름)
5. [핵심 기술](#5-핵심-기술)
6. [검증 체계](#6-검증-체계)
7. [주요 설계 결정](#7-주요-설계-결정)
8. [문제 해결 사례](#8-문제-해결-사례)
9. [결과](#9-결과)
10. [빠른 시작](#10-빠른-시작)
11. [리포지토리 구조](#11-리포지토리-구조)
12. [문서 지도](#12-문서-지도)
13. [한계와 다음 단계](#13-한계와-다음-단계)

---

## 1. 프로젝트 개요

| 항목 | 내용 |
|---|---|
| 한 줄 설명 | 입출항 기록마다 카탈로그 후보를 모으고 LambdaRank로 순위를 매겨 `vessel_id` 하나를 고르는 엔티티 매칭 파이프라인 |
| 대회 주제 | AI를 활용한 선박 정보 표기 차이 해소 (입출항 기록과 표준 선박 제원정보의 매칭) |
| 입력 | 기록 한 행: 선박명, 호출부호, 총톤수, 국제총톤수, 국적, 선종, 입항 연도 |
| 출력 | 카탈로그 78,595척 중 한 척의 `vessel_id` |
| 평가식 | `0.7 × 한글 기록 정확도 + 0.3 × 비한글 기록 정확도`. 한글 여부는 기록의 선박명 표기로 가른다 |
| 제출 방식 | `script.py`, `requirements.txt`, `model/`을 묶은 zip을 올리면 평가 서버가 비공개 `test.csv`로 실행한다 |
| 평가 서버 | Ubuntu 22.04, NVIDIA L4, 6 vCPU, RAM 26 GB, Python 3.11. 패키지 설치 10분, 추론 30분 이내이고 추론 중에는 인터넷이 끊긴다 |
| 규칙 | 외부 선박 데이터 금지, 공개된 범용 사전학습 가중치만 허용, 평가 행마다 그 행의 값과 공식 데이터만으로 예측, 하루 제출 5회 |
| 소프트웨어 | Python 3.11, LightGBM 4.6, RapidFuzz 3.14, pandas 2.0, NumPy 1.26. 언어 모델 읽기에만 PyTorch와 Transformers |
| 규모 | Python 12개 파일 약 3,900줄, 쌍 특징 66개, LambdaRank 모델 4개 |
| 결과 | Public 0.7947 (v1)에서 0.91404 (최종 제출 v16k). v16k의 Private 점수는 0.84328이다. 최종 순위는 저장소에 기록이 없다 |

train은 12,222행이고 그중 한글 이름은 1,191행이다. 한글 행은 열 중 하나꼴인데 점수에서는 0.7을 차지하므로, 한글 이름을 영문 카탈로그 이름과 맞추는 일이 점수 대부분을 정한다.

<p align="center">
  <img src="docs/assets/data-profile.png" alt="데이터 분포 그림 세 칸. 한글 이름 행은 전체의 9.7%지만 점수 비중은 70%이다. 카탈로그는 500톤 미만 선박이 21%인데 train 정답에는 거의 없다. train의 라틴 이름은 65%가 카탈로그 이름과 같고 23%는 한 글자, 11%는 두 글자 다르다" width="900"><br>
  <sub>train과 카탈로그에서 센 값. 500톤 미만 선박은 카탈로그의 21%인데 train 정답에는 12,222행 중 1행뿐이다. 수치는 <a href="docs/assets/src/build_figure_data.py">build_figure_data.py</a>가 집계했고, 기록이나 선박 이름은 그림과 저장소 어디에도 싣지 않았다.</sub>
</p>

대회 데이터는 재배포가 금지되어 있어 `data/`, 학습한 랭커, train에서 만든 조회 표는 저장소에 없다. 코드와 설정, 집계한 숫자만 올렸다.

## 2. 해결한 문제

| 문제 | 왜 어려운가 | 이 저장소의 답 | 설명 |
|---|---|---|---|
| 한글 기록과 영문 카탈로그 | 같은 이름을 적는 문자가 달라 문자열 거리로는 비교할 수 없다 | 양쪽 이름을 같은 발음 키로 바꾸고, 읽는 방법을 여러 개 시도한다 | [5.1](#51-발음-키) |
| 78,595척 중 한 척 | 행마다 카탈로그 전체를 채점하기에는 후보가 너무 많고, 한글 행과 톤수가 정확히 같은 선박만 평균 8.8척이다 | 이름과 톤수로 후보를 모은 뒤, 쌍 특징을 LambdaRank로 채점한다 | [5.2](#52-후보-검색), [5.3](#53-쌍-특징과-lambdarank) |
| 평가 기록이 train과 다르게 적혀 있음 | 처음 보는 선박으로 나눈 교차검증은 0.99를 넘는데 Public은 0.80 안팎이었다 | 이름과 톤수를 망가뜨린 사본으로 학습하고, 같은 손상을 준 검증 행으로 잰다 | [5.4](#54-손상-사본-학습), [6.1](#61-그룹-교차검증과-스트레스-모드) |
| 리더보드는 숫자 하나만 보여 줌 | 한글과 라틴 중 어디서 틀리는지, 어떤 손상이 있는지 알 수 없다 | 일부 행에만 답하는 진단 제출로 점수를 정답 행 수로 푼다 | [6.2](#62-진단-제출로-public-점수-풀기) |
| 읽을 수 없는 이름 | 자판 오입력, 한자음 표기, 뜻을 옮긴 이름은 발음 키로 읽히지 않는다 | 가설마다 읽기 스위치를 하나씩 만들어, 자기 조건이 맞는 행만 바꾼다 | [5.5](#55-보조-읽기-스위치), [5.6](#56-언어-모델-읽기) |
| 서버에서 한 번에 돌아야 함 | 실행 오류는 고칠 기회 없이 제출 한 번을 쓴다 | zip을 가짜 서버 폴더에 풀어 여덟 가지 입력으로 미리 돌린다 | [6.4](#64-제출-전-사전-실행) |

## 3. 시스템 구성

```mermaid
flowchart TB
  subgraph B["만들기: 학습과 추론이 같은 코드를 쓴다"]
    direction LR
    DATA[("train.csv 12,222행<br/>vessel_catalog.csv 78,595척")]
    TR["tools/train.py<br/>그룹 CV, 스트레스 모드,<br/>손상 사본, 최종 학습"]
    SUB["submit/<br/>script.py, model/vlib.py,<br/>LambdaRank 모델 4개,<br/>조회 표와 설정"]
    PK["tools/package.py<br/>zip으로 묶고<br/>가짜 서버 폴더에서 8회 실행"]
    Z(["submit_vN.zip<br/>서버에서 인터넷 없이 실행"])
    DATA --> TR --> SUB --> PK --> Z
  end
  subgraph M["재기: Public 행이 어떻게 생겼는지"]
    direction LR
    PR["tools/probe.py<br/>zip을 진단 제출로 바꿈"]
    LB["DACON 서버<br/>소수 열 자리 Public 점수"]
    DEC["점수에서 푼<br/>한글·라틴 정답 수"]
    FP["tools/fingerprint.py<br/>같은 zip을<br/>손상시킨 train 행으로 실행"]
    CMP{{"어떤 손상이 Public 수치와 맞는가<br/>맞는 손상이 다음에 만들 것"}}
    PR --> LB --> DEC --> CMP
    FP --> CMP
  end
  B -- "zip" --> M
```

<p align="center"><sub>위쪽은 제출물을 만드는 길, 아래쪽은 제출물로 평가 데이터를 재는 길이다. 같은 그림의 영문 PNG는 <a href="docs/assets/system-architecture.png">docs/assets/system-architecture.png</a>에 있다.</sub></p>

| 구성 요소 | 파일 | 하는 일 |
|---|---|---|
| 공용 라이브러리 | [`submit/model/vlib.py`](submit/model/vlib.py) | 정규화, 발음 키, 카탈로그 색인, 후보 검색, 쌍 특징. 학습과 추론이 이 파일 하나를 같이 쓴다 |
| 추론 진입점 | [`submit/script.py`](submit/script.py) | 호출부호 조회, 후보 채점, 보조 읽기 적용, `output/submission.csv` 쓰기 |
| 언어 모델 읽기 | [`submit/model/lmread.py`](submit/model/lmread.py) | 한글 이름을 영문 등록명으로 되돌려 읽는 모듈 (`LM_READ`) |
| 학습 | [`tools/train.py`](tools/train.py) | 그룹 교차검증, 스트레스 모드, 손상 사본 생성, 최종 랭커 학습 |
| 묶기 | [`tools/package.py`](tools/package.py) | zip 생성과 사전 실행 여덟 번 |
| 진단 제출 | [`tools/probe.py`](tools/probe.py) | 지정한 행만 답하고 나머지는 더미 선박을 내는 제출로 변환 |
| 손상 지문 | [`tools/fingerprint.py`](tools/fingerprint.py) | 완성된 zip을 손상시킨 train 행으로 돌려 probe와 같은 형태로 보고 |
| 한자음 표 | [`tools/build_hanja.py`](tools/build_hanja.py) | 공개 문자 사전에서 음절별 한국 한자음 표 생성 (`HANJA_READ`) |
| 언어 모델 도구 | [`tools/lm_eval.py`](tools/lm_eval.py), [`tools/lm_read.py`](tools/lm_read.py), [`tools/package_lm.py`](tools/package_lm.py), [`tools/build_lm_shots.py`](tools/build_lm_shots.py) | 모델과 프롬프트 비교, few-shot 예시 생성, 모델을 넣은 zip 묶기 |

검색 범위 같은 설정은 학습할 때 [`settings.json`](submit/model/settings.json)에 기록되고 `script.py`가 [그대로 적용한다](submit/model/vlib.py#L858-L871). 그래서 설정이 다른 변형 모델 여러 개가 `vlib.py` 한 벌을 같이 쓴다. 도구별 옵션은 [docs/tools.md](docs/tools.md)에 있다.

## 4. 추론 흐름

```mermaid
flowchart TB
  subgraph R1["1. 기록을 읽고 후보를 모은다"]
    direction LR
    A["입출항 기록<br/>이름, 호출부호,<br/>톤수 둘, 국적, 선종"] --> N["유니코드 재조합,<br/>문자로 적힌 톤수 읽기"]
    N --> L{"train에서 본<br/>호출부호인가"}
    L -- 예 --> LO(["조회로 바로<br/>vessel_id"])
    L -- 아니오 --> K{"이름에 한글<br/>음절이 있는가"}
    K -- 아니오 --> LC["라틴 후보<br/>편집 거리, 드문 단어,<br/>단어 접두, 톤수"]
    K -- 예 --> HC["한글 후보<br/>발음 키, 톤수,<br/>소리가 비슷한 단어"]
  end
  subgraph R2["2. 후보마다 점수를 매겨 고른다"]
    direction LR
    F["쌍 특징<br/>이름, 톤수,<br/>선종, 국적"] --> RK["그 문자의 LambdaRank 한 쌍,<br/>두 모델 평균"]
    RK --> FB["보조 읽기<br/>IME_DECODE, IME_ENCODE,<br/>MIXED_LATIN, HANJA_READ,<br/>LM_READ"]
    FB -- "읽기의 조건이 맞으면<br/>그 읽기의 선박" --> OUT(["vessel_id"])
    FB -- "아니면 1위 후보" --> OUT
  end
  R1 -- "후보" --> R2
```

<p align="center"><sub>기록 한 행이 <code>vessel_id</code>가 되기까지. 영문 PNG는 <a href="docs/assets/inference-flow.png">docs/assets/inference-flow.png</a>에 있다.</sub></p>

1. 선박명, 선종, 국적을 NFC로 [다시 조합한다](submit/script.py#L57-L60). macOS에서 내보낸 분해형 한글은 그대로 두면 한글로 세지 않기 때문이다. `12,345`나 `12345 GT`처럼 문자로 적힌 톤수도 [숫자로 읽는다](submit/model/vlib.py#L91-L100).
2. train에 있는 호출부호는 [그 선박으로 바로 답한다](submit/model/vlib.py#L1403-L1410). Public에는 이런 행이 없다는 것을 조회를 끈 제출로 확인했다.
3. 이름에 한글 음절이 있으면 한글 쪽, 없으면 라틴 쪽 [검색기](submit/model/vlib.py#L1175-L1185)로 간다.
4. 기록과 후보 한 쌍마다 [특징 66개](submit/model/vlib.py#L748-L765)를 만든다.
5. 그 문자를 맡은 LambdaRank 두 개의 점수를 [평균해](submit/script.py#L33-L49) 1위 후보를 고른다.
6. 켜져 있는 [읽기 스위치](submit/script.py#L85-L181)가 자기 조건을 만족하는 행만 다른 선박으로 바꾼다.

모든 행은 자기 행의 값, 카탈로그, train에서 만든 표만으로 예측한다. 다른 평가 행을 참고하지 못하게 한 대회 규칙 때문이고, [`package_lm.py`](tools/package_lm.py)는 순서를 뒤집은 절반만 다시 돌려 행마다 예측이 같은지 확인한다.

## 5. 핵심 기술

옵션 이름과 임계값까지 적은 설명은 [docs/method.md](docs/method.md)에 있다.

### 5.1 발음 키

한글 이름과 영문 이름을 자음과 모음 부류만 남긴 같은 키로 바꾼다. 한쪽 읽기만으로는 맞지 않는 이름이 많아서 양쪽 모두 여러 방법으로 읽고, 어느 한 쌍이라도 가까우면 가까운 이름으로 본다.

<p align="center">
  <img src="docs/assets/phonetic-keys.png" alt="한글 기록과 카탈로그 이름 일곱 쌍의 발음 키 표. 글로비스 선과 GLOVIS SUN은 KLOPISON, 성호와 SEONGHO는 SEONHO, 톈진과 TIANJIN은 TIENSIN, 선전과 SHENZHEN은 SONSON, 아르페지오와 ARPEGGIO는 ALPESIO, 케이엠티씨와 KMTC는 약어 KMTC로 같아지고, 얼라이언스와 ALLIANCE는 편집 하나 차이다" width="900"><br>
  <sub><code>vlib.korean_variants()</code>와 <code>vlib.english_key()</code>가 실제로 내놓은 키. 파란 칸이 양쪽에서 만난 읽기다. 표를 만든 코드는 <a href="docs/assets/src/make_cards.py">make_cards.py</a>.</sub>
</p>

| 읽기 | 예 | 코드 |
|---|---|---|
| 한글을 소리 그대로 | 글로비스 선 = GLOVIS SUN | [`hangul_key`](submit/model/vlib.py#L292-L296) |
| 국어의 로마자 표기법 (한국어 단어) | 성호 = SEONGHO | [`romanized_key`](submit/model/vlib.py#L298-L317) |
| ㅓ를 영어의 약한 모음으로 | 얼라이언스 = ALLIANCE | [`hangul_key`의 `eo`](submit/model/vlib.py#L292-L296) |
| 영어 철자 규칙, TH·CH 대안 포함 | sea = 씨, eagle = 이글 | [`english_key`](submit/model/vlib.py#L117-L222) |
| 중국어 이름용 한국식 병음 | 톈진 = TIANJIN, 선전 = SHENZHEN | [`_rules(pinyin=True)`](submit/model/vlib.py#L117-L207) |
| R을 살리는 유럽식 읽기 | 아르페지오 = ARPEGGIO | [`_rules(keep_r=True)`](submit/model/vlib.py#L117-L207) |
| 알파벳을 읽은 소리를 약어로 | 케이엠티씨 = KMTC | [`spell_acronym`](submit/model/vlib.py#L326-L338) |
| train에서 배운 한글 단어와 영어 단어 사전 | 각 train 행은 자기 선박을 뺀 사전을 쓴다 | [`fit_tables`](submit/model/vlib.py#L710-L743) |

### 5.2 후보 검색

검색 단계는 정답을 후보 안에 남기는 데까지만 맡고, 순위는 랭커가 정한다.

- 라틴 이름은 대문자로 바꾸고 `M/V` 같은 접두어를 뗀 뒤 편집 거리로 찾는다. 이름이 바뀐 선박은 같은 톤수와 드문 공통 단어로, 단어를 빼먹거나 줄여 쓴 기록은 단어 접두(KENSIN = KENSINGTON)로 찾는다. [`english_candidates`](submit/model/vlib.py#L996-L1055)
- 한글 이름은 `호`와 `제N호`를 떼고 발음 키로 바꾼 뒤, 톤수가 가까운 선박 중 이름이 비슷한 순으로 모은다. 기록이 단어를 빼먹을 수 있어서 소리가 비슷한 단어를 공유하는 이름도 더하고, 기록된 톤수와 정확히 같은 선박은 이름이 달라도 넣는다. [`korean_candidates`](submit/model/vlib.py#L1125-L1173)
- `gross_tonnage`만 있는 한글 행은 1.8배 위까지 찾는다. 한국 선박의 국내 총톤수가 카탈로그의 국제 총톤수보다 5\~30% 작기 때문이다.
- 톤수가 없는 기록은 카탈로그 전체에서 이름 전체 발음이 가장 비슷한 선박을 찾는다. [`name_candidates`](submit/model/vlib.py#L1076-L1095)

교차검증은 정답이 후보에 남은 비율(`*_recall`)을 정확도와 따로 보고한다. 오답이 검색 탓인지 순위 탓인지 가르는 데 쓴다.

### 5.3 쌍 특징과 LambdaRank

기록과 후보 한 쌍을 [특징 66개](submit/model/vlib.py#L748-L765)로 바꾼다. 톤수 차이는 로그 비율의 절댓값이라 카탈로그의 1/6인 기록과 6배인 기록이 똑같이 멀다. 선종과 국적은 train에서 기록의 값과 카탈로그의 값이 함께 나온 빈도로 채점한다. 이름 특징은 편집 거리 계열과 발음 키 계열을 [따로](submit/model/vlib.py#L1233-L1380) 만든다.

랭커는 LightGBM LambdaRank다([설정](tools/train.py#L33-L49): 400라운드, 잎 31개, 학습률 0.05, 한글 행 가중치 4). 문자마다 두 개를 쓰는데 하나는 모든 특징을, 다른 하나는 거친 검색 점수(`k_pre`, `k_pre_rank`)를 뺀 특징을 본다. 라틴 행은 [따로 학습한 한 쌍](tools/train.py#L749-L784)이 맡는다. 라틴 이름을 망가뜨린 사본은 이 쌍만 본다. 공용 모델에 넣으면 한글 정확도가 떨어졌기 때문이다.

<p align="center">
  <img src="docs/assets/feature-families.png" alt="v15m 랭커 두 쌍이 특징 묶음별로 얻은 분할 이득의 비율을 나란히 그린 막대 그래프. 한글 행을 맡은 쌍은 선종과 국적 45%, 발음 키 30%, 철자 거리 14%, 톤수 10%이고, 라틴 행을 맡은 쌍은 톤수 52%, 발음 키 18%, 선종과 국적 16%, 철자 거리 13%이다" width="900"><br>
  <sub>v15m 랭커 파일에서 읽은 분할 이득(gain)을 특징 묶음으로 더한 비율. 한글 쪽은 발음 키와 선종·국적에, 라틴 쪽은 톤수에 기댄다. 두 쌍 모두 모든 행으로 학습하고 평균을 낼 때만 문자별로 나눠 쓴다.</sub>
</p>

### 5.4 손상 사본 학습

train의 한글 행은 톤수가 빠지는 일이 없고 오차도 9.3%를 넘지 않는다. 라틴 이름은 65%가 카탈로그 이름과 글자까지 같다. 평가 기록은 그렇지 않다는 것을 [6.2](#62-진단-제출로-public-점수-풀기)의 진단 제출로 확인한 뒤, 학습 행을 일부러 망가뜨린 사본을 더했다.

- 이름: 무작위 글자 편집, train 이름에 실제로 나타나는 편집(글자 중복, 이웃 글자 바꿈, 글자나 공백 빠짐), 한글 음절 교체와 누락, 단어 누락과 자르기. [`perturb_name`](tools/train.py#L247-L390)
- 톤수: 그대로 두거나 10%, 20%까지 흔든다. 비율은 `--noisy-tonnage`로 정한다. [`noisy_copy`](tools/train.py#L452-L524)
- 선종과 국적: 사본 일부는 다른 기록의 값으로 바꾸거나 지운다. 이름이 망가진 사본에서는 선종이 상대적으로 강한 단서가 되어 랭커가 선종을 지나치게 믿었기 때문이다(`--noisy-fields`).

사본을 더한 v10n은 깨끗한 교차검증이 v8과 같으면서 Public은 0.8275에서 0.8931이 됐다. 사본의 종류와 비율을 바꿔 가며 잰 숫자는 [실험 기록](docs/experiment-log.md#결과-기록)에 있다.

### 5.5 보조 읽기 스위치

발음 키로 읽히지 않는 이름에 대한 가설마다 읽기를 하나씩 만들었다. 읽기는 `settings.json`의 스위치이고, 자기 조건을 만족하는 행만 바꾼다. 해당하지 않는 행의 예측은 끄기 전과 글자까지 같으므로, 스위치만 켠 제출의 Public 점수가 기준 제출과 끝자리까지 같으면 평가 데이터에 그런 기록이 없다는 뜻이다.

<p align="center">
  <img src="docs/assets/fallback-readers.png" alt="보조 읽기 여섯 개를 정리한 표. JAMO_KEYS는 조합되지 않은 자모를 소리 부류로 읽고, IME_DECODE는 히ㅐ퍈 녀ㅜ를 GLOVIS SUN으로, IME_ENCODE는 RMFFHQLTM TJS를 글로비스 선으로, MIXED_LATIN은 GLOVIS SUN호에서 GLOVIS SUN을, HANJA_READ는 금성을 JIN XING으로, LM_READ는 바다 공주를 SEA PRINCESS로 읽는다. 오른쪽 칸에는 각 스위치를 켠 제출의 Public 점수가 기준과 같았는지가 적혀 있다" width="900"><br>
  <sub>읽기 여섯 개와 각 가설의 판정. 가운데 칸의 변환은 <code>vlib.py</code>의 함수를 실제로 호출한 결과다.</sub>
</p>

| 스위치 | 읽는 기록 | 받아들이는 조건 | 코드 |
|---|---|---|---|
| `JAMO_KEYS` | 자모 단위 오타로 음절이 깨진 이름 (그ᅳ랜드) | 조건 없음. 자모를 소리 부류로 읽어 키에 넣는다 | [`_syllables`](submit/model/vlib.py#L273-L290) |
| `IME_DECODE` | 영문 선명을 한글 자판 상태로 친 기록 (히ㅐ퍈 녀ㅜ) | 키로 되돌린 글자의 모음 비율, 1위 후보와의 편집 거리, 톤수 차이 | [`ime_keys`](submit/model/vlib.py#L461-L477), [`ime_accept`](submit/model/vlib.py#L529-L547) |
| `IME_ENCODE` | 한글 선명을 영문 자판 상태로 친 기록 (RMFFHQLTM TJS) | 음절로 깨끗하게 조합되고, 한글 랭커의 1위 점수가 라틴 랭커보다 충분히 높을 때 | [`ime_typed`](submit/model/vlib.py#L485-L527), [`ime_encode_accept`](submit/model/vlib.py#L549-L563) |
| `MIXED_LATIN` | 영문 이름에 한글 표지가 붙은 기록 (GLOVIS SUN호) | 한글 표지를 떼면 영문 이름만 남을 때. 괄호 병기는 발음 키가 절반 이상 같을 때 | [`latin_reading`](submit/model/vlib.py#L573-L595) |
| `HANJA_READ` | 중국·일본 선명을 한국 한자음으로 적은 기록 (금성 = JIN XING) | 음절마다 한자음이 맞고, 랭커의 1위 점수가 0 미만이며 톤수 차이가 15% 이내 | [`HanjaReader`](submit/model/vlib.py#L1460-L1608) |
| `LM_READ` | 이름의 뜻을 옮긴 기록 (바다 공주 = SEA PRINCESS) | 언어 모델이 읽은 영문의 라틴 랭커 점수가 한글 1위보다 `LM_MARGIN` 넘게 높을 때 | [`lmread.Reader`](submit/model/lmread.py#L43-L74) |

v15m에는 `HANJA_READ`와 `MIXED_LATIN`이 켜져 있고, 마지막 제출 v16k에는 `LM_READ`까지 켜져 있다.

### 5.6 언어 모델 읽기

train의 한글 이름은 모두 소리를 옮긴 것이라, 뜻을 옮긴 이름은 발음 키로 읽을 수 없다. train에 없는 선박 44척의 이름을 뜻으로 옮겨 넣으면 v14h는 톤수가 정확해도 0.273만 맞혔다. `LM_READ`는 공개 사전학습 언어 모델이 한글 이름을 영문 등록명으로 되돌려 읽게 하고, 그 영문을 라틴 랭커로 채점한다. 이름마다 따로 빔 탐색으로 읽으므로 같은 이름은 다른 행과 상관없이 항상 같게 읽힌다.

<p align="center">
  <img src="docs/assets/lm-read-eval.png" alt="언어 모델 읽기를 켜기 전과 후의 정확도를 평가 세트 일곱 개에서 비교한 점 그래프와, 번역식 이름에서 모델 두 개의 첫 번째 읽기가 카탈로그 이름과 같았던 비율을 그린 막대 그래프. 번역식 이름은 0.106에서 0.712로 오르고, 깨끗한 train 이름은 0.998에서 0.996으로 조금 내려간다. 첫 읽기 정확도는 Kanana가 0.48에서 0.50, Qwen이 0.27에서 0.32이다" width="900"><br>
  <sub>노트북(RTX 5060 Laptop)에서 1,852행으로 잰 결과. 뜻을 옮긴 이름이 가장 크게 오르고 철자가 깨진 이름도 함께 오른다. 영문으로 다시 읽으면 철자 손상에 더 강한 라틴 랭커가 고르기 때문이다.</sub>
</p>

<p align="center">
  <img src="docs/assets/terminal-lm-eval.png" alt="tools/lm_eval.py 출력 일부. Kanana 1.5 2.1B가 이름 1,665개를 이름당 0.55초에 읽었고, LM_MARGIN 값별 세트 정확도 표 아래에 RECOMMEND margin=0 FAIRSET=0.8096 (no LM: 0.5826) 줄이 있다" width="900"><br>
  <sub><a href="tools/lm_eval.py"><code>tools/lm_eval.py</code></a> 출력 일부(2026-10-27). <code>LM_MARGIN</code>을 낮출수록 번역식 이름은 오르고 깨끗한 이름은 조금 내려간다. 마지막 줄이 추천 설정이다.</sub>
</p>

<p align="center">
  <img src="docs/assets/terminal-package-lm.png" alt="tools/package_lm.py 실행 기록. 300행을 93초에, 순서를 뒤집은 절반 150행을 54초에 추론해 행마다 예측이 같은지 확인하고 4,638,957,625바이트 zip을 썼다" width="900"><br>
  <sub>모델을 넣은 v16k zip을 묶은 기록(2026-10-27). zip은 약 4.6 GB로 제출 한도 10 GB 안이고, 순서를 바꿔 다시 돌려도 행마다 예측이 같았다.</sub>
</p>

v16k의 Public 점수는 0.91404로, 같은 랭커에 이 읽기만 끈 v15m(0.8943)보다 높았다. 정답 수로 푼 값은 [9장](#9-결과)에 있다.

## 6. 검증 체계

교차검증과 스트레스 모드로 변형을 비교하고, 진단 제출로 평가 데이터를 재고, 손상 지문으로 둘을 견주고, 사전 실행으로 제출이 서버에서 멈추지 않는지 확인한다.

### 6.1 그룹 교차검증과 스트레스 모드

같은 선박의 기록이 학습과 검증에 나뉘어 들어가지 않도록 [선박 단위로 나눈다](tools/train.py#L169-L179). 검증 폴드의 선박은 랭커도, 한글 단어 사전도 본 적이 없다. 검증 행에는 [스트레스 모드](tools/train.py#L392-L450)로 손상을 준 사본도 함께 채점한다. 톤수 지우기와 흔들기, 음절·자모·글자 편집, 단어 누락, 자르기, 자판 오입력, 선종과 국적 바꾸기 등이 있고 `+`로 이어 붙일 수 있다. 전체 목록은 [method.md의 3장](docs/method.md#3-스트레스-검증)에 있다.

<p align="center">
  <img src="docs/assets/terminal-cv-onefold.png" alt="tools/train.py 한 폴드 교차검증 출력. 한글 0.989, 라틴 0.9986, 점수 0.9921이고, 스트레스 모드별 정확도와 정답이 후보에 남은 비율이 이어진다" width="900"><br>
  <sub>기본 설정으로 한 폴드를 다시 돌린 출력(2026-12-09). 깨끗한 행은 한글 0.989, 라틴 0.999인데 음절 둘이 바뀐 한글 행(<code>k_hspell2</code>)은 0.819, 60%에서 잘린 라틴 이름(<code>e_trunc</code>)은 0.665다.</sub>
</p>

<p align="center">
  <img src="docs/assets/stress-matrix.png" alt="제출 여섯 개(v1, v3, v6, v8, v10n, v15m)를 손상 모드별 train 행으로 돌린 정확도 히트맵. 한글 18개 모드와 라틴 17개 모드. 첫 단어가 빠진 한글 이름은 v1 0.37에서 v6 0.96으로, 잘린 라틴 이름은 v1 0.10에서 v10n 0.89로 오르고, 톤수가 크게 틀린 라틴 행은 v6까지 1.00이다가 v10n 0.57, v15m 0.50으로 내려간다" width="900"><br>
  <sub>완성된 제출 zip 여섯 개를 같은 손상 행(모드마다 250행)으로 다시 돌린 결과(2026-12-09, <a href="docs/assets/src/stress_matrix.py">stress_matrix.py</a>). 랭커가 학습한 선박이라 값이 실제보다 높으므로 버전끼리 비교하는 데만 쓴다. 대부분의 손상에서 뒤 버전이 낫지만, 톤수가 크게 틀린 라틴 행은 뒤 버전이 못하다. 뒤 버전의 라틴 랭커가 톤수에 더 기대기 때문이다. Public에서 톤수를 지워 고쳐지는 라틴 오답이 16행뿐이어서 그대로 두었다.</sub>
</p>

### 6.2 진단 제출로 Public 점수 풀기

리더보드 점수는 소수 열 자리까지 나오고, 두 정확도의 가중합이다. [`tools/probe.py`](tools/probe.py#L52-L214)는 제출 zip을 고른 행에만 답하는 제출로 바꾼다. 나머지 행에는 절대 정답이 될 수 없는 더미 선박을 내므로, 점수가 줄어든 만큼이 그 행들의 정답 수다.

<p align="center">
  <img src="docs/assets/probe-decoding.png" alt="v8의 Public 점수 0.8275076705와 latin_only probe 점수 0.2643497758에서 한글 428/532, 라틴 3,144/3,568을 푸는 계산을 세 칸으로 보인 그림" width="900"><br>
  <sub>v8 점수와 라틴 전용 probe 점수 두 개로 한글과 라틴 정답 수를 푼 계산. Public 세트의 행 수(한글 532, 라틴 3,568)도 점수 두 개의 소수 자리에서 같은 방법으로 구했다.</sub>
</p>

같은 방법으로 평가 기록이 train과 어디가 다른지 쟀다.

<p align="center">
  <img src="docs/assets/train-vs-public.png" alt="같은 지표를 train과 Public에서 잰 값을 비교한 막대 그래프. 한글 이름 행 비율 9.7% 대 13.0%, 카탈로그 이름과 같은 라틴 이름 64.7% 대 25.6%, 이름만으로 맞힌 라틴 행 98.5% 대 82.7%, 이름만으로 맞힌 한글 행 97.3% 대 67.9%" width="900"><br>
  <sub>회색은 train에서, 파란색은 probe로 Public에서 잰 값이다. 평가 기록의 이름은 두 문자 모두 train보다 훨씬 많이 손상돼 있다.</sub>
</p>

| probe | 잰 것 | 결과 | 다음에 한 일 |
|---|---|---|---|
| `latin_only` | 한글과 라틴 정확도 분리 | v8 한글 0.805, 라틴 0.881. 두 문자 모두 교차검증보다 훨씬 낮다 | 라틴 행도 손상에 대비 |
| `nolookup` | train 호출부호를 가진 평가 행 | 조회를 꺼도 점수가 끝자리까지 같다. 그런 행이 없다 | 조회에 기대지 않음 |
| `latin_nameonly` | 이름만으로 맞는 라틴 행 | 0.827 (train 조건은 0.985) | 넓은 검색과 손상 사본 (v9, v10n) |
| `tonexact_exact` | train처럼 생긴 행의 수 | 카탈로그 이름과 같은 라틴 이름은 약 26% (train 65%), 맞힌 한글 458행 중 307행은 톤수까지 정확 | 톤수를 더 믿는 라틴 랭커(v10t)와 비교 |
| `rank2` | 오답 중 정답이 2순위인 행 | 한글 74행 중 21행, 라틴 113행 중 66행 | 한글 오답은 이름을 읽지 못해 생긴다고 판단 |
| `nameonly_tonfix` | 이름만으로 맞는 한글 행, 톤수를 지우면 고쳐지는 라틴 오답 | 한글 532행 중 361행, 라틴 16행 | 톤수 가설을 접고 읽기 스위치로 |

probe 모드 전체는 [docs/tools.md](docs/tools.md#진단-제출-toolsprobepy)에, 날짜별 해석은 [실험 기록의 경과](docs/experiment-log.md#경과)에 있다.

### 6.3 손상 지문

[`tools/fingerprint.py`](tools/fingerprint.py)는 완성된 zip을 손상시킨 train 행으로 돌려 probe가 Public에서 재는 것과 같은 값을 낸다. 정확도, 오답 중 정답이 2순위였던 비율, 정답이 후보에 남은 비율, 정답 중 기록 톤수가 정확히 같은 비율이다. 손상 종류마다 이 값을 Public 수치와 견줘, 맞는 손상을 다음 가설로 삼았다.

<p align="center">
  <img src="docs/assets/terminal-fingerprint.png" alt="tools/fingerprint.py 출력. submit_v15m을 한글 손상 다섯 가지로 돌린 정확도, rank2 비율, 후보 재현율, 톤수 일치 비율이 한 줄씩 나온다. clean 1.000, hspell2 0.923, jgen3 0.867, dropfirst 0.970, hspell2+u15 0.797" width="900"><br>
  <sub>v15m zip의 한글 손상 지문(2026-12-09 재실행). 자모 편집 세 개(<code>jgen3</code>)의 0.867이 Public 한글 정확도 0.861과 가까워 자모 오타 가설을 세웠고, <code>JAMO_KEYS</code>를 켠 제출로 기각했다.</sub>
</p>

### 6.4 제출 전 사전 실행

[`tools/package.py --smoke`](tools/package.py#L75-L135)는 zip을 서버와 같은 폴더 구조에 풀어 여덟 가지 입력으로 돌린다. 그대로, 처음 보는 호출부호, 빈 이름과 잘못된 톤수, 분해형 유니코드, 자모 오타, 한글 자판 오입력, 영문 자판 오입력, 한글 표지가 붙은 영문 이름이다. 업로드 파일명이 30자를 넘으면 거부한다.

<p align="center">
  <img src="docs/assets/terminal-smoke.png" alt="tools/package.py --smoke 출력. 2.66 MB zip을 만들고 여덟 가지 입력으로 실행한 결과가 차례로 나온다. 조회 1.0, 랭커 1.0, 이상한 입력 12행 통과, 분해형 유니코드 1.0, 자모 오타 0.935, 영문 이름에 한글 표지 0.97" width="900"><br>
  <sub>v15m 모델을 다시 묶어 돌린 사전 실행(2026-12-09). 자판 오입력 두 가지의 점수가 낮은 것은 v15m에서 <code>IME_DECODE</code>와 <code>IME_ENCODE</code>가 꺼져 있어서다. 이 두 실행은 멈추지 않는지만 본다.</sub>
</p>

## 7. 주요 설계 결정

| 결정 | 버린 대안 | 얻은 것 | 치른 대가 |
|---|---|---|---|
| 후보 검색과 랭킹을 나눔 | 가장 비슷한 이름 하나를 바로 고르기 | 검색 재현율과 순위 오류를 따로 잰다. 랭커는 행마다 후보 수십에서 백수십 개만 본다 | 검색을 넓히면 랭커도 다시 학습해야 한다. 넓은 검색만 붙였을 때 손상 행 정확도가 0.718에서 0.583으로 떨어졌다 |
| 한글과 영문을 공통 발음 키로 비교 | 한글을 로마자 한 가지로만 옮기기 | 한국어, 영어, 중국어, 유럽식 이름을 규칙만으로 읽는다. train에 없는 선박에도 통한다 | 읽기 규칙을 손으로 써야 하고, 뜻을 옮긴 이름은 읽지 못한다 |
| 문자별 랭커 한 쌍 | 공용 랭커 하나 | 라틴 이름 사본을 라틴 쌍에만 보여 한글 정확도를 지켰다 | 모델 파일이 넷으로 늘고 한 쌍씩 따로 학습한다 |
| 깨끗한 CV보다 손상 행 검증을 우선 | 교차검증 점수로 변형 고르기 | Public과 같은 방향으로 움직이는 지표. v8에서 v10n으로 6.6점 | 손상 사본으로 학습한 모델끼리는 train 행으로 비교할 수 없어 한 폴드 CV(약 15\~20분)를 따로 돌린다 |
| 보조 읽기는 조건부 스위치 | 읽기마다 랭커를 다시 학습 | 해당 없는 행의 예측이 변하지 않아, 제출 하나가 가설 하나의 시험이 된다 | 받아들이는 조건을 읽기마다 손으로 정하고 오변경을 따로 재야 한다 |
| 하루 5회 제출의 일부를 probe에 씀 | 모든 제출을 점수 올리기에 쓰기 | 한글과 라틴의 정답 수, 평가 기록의 손상 정도를 숫자로 안다 | 점수를 올릴 제출 기회가 줄어든다 |
| 학습과 추론이 `vlib.py` 한 벌, 설정은 `settings.json` | 변형마다 코드를 복사 | 학습과 추론의 특징이 어긋날 수 없고, 변형 여러 개를 동시에 학습한다 | 옛 랭커와의 호환을 위해 특징은 항상 뒤에만 덧붙인다 |

## 8. 문제 해결 사례

| 증상 | 원인 | 조치 |
|---|---|---|
| 톤수 손상에 대비한 v4가 0.8080에서 0.7695로 하락 | train 한글 행의 톤수는 오차가 9.3% 이내라 교차검증이 톤수 구간 검색을 과대평가한다고 보고 톤수를 흔든 사본을 넣었다. 실제 평가 기록은 톤수보다 이름이 달랐다 | 톤수 사본을 빼고 단어 수준 검색과 첫 단어를 뺀 사본을 넣었다 (v6, 0.8204). 이후 probe로 톤수가 대체로 정확하다는 것을 직접 쟀다 |
| 검색을 넓히자 손상 행이 오히려 0.718에서 0.583으로 | 깨끗한 행으로 학습한 랭커가 톤수를 너무 믿어, 새로 들어온 톤수 가까운 후보가 이겼다 | 넓힌 검색과 같은 손상을 준 사본으로 랭커를 다시 학습했다 (v9a) |
| 손상 사본을 넣자 다른 기록의 선종에 약해짐 (0.995에서 0.957) | 이름이 망가진 사본에서는 선종이 상대적으로 강한 단서가 됐다 | 사본의 20%에 틀리거나 빈 선종을 줬다 (v10n, 0.993) |
| `IME_ENCODE`가 짧은 라틴 이름 70건을 잘못 바꿈 | 잘리거나 단어가 빠진 이름(SHAN, EURO)이 두벌식으로 치면 한글 음절이 되고, 발음 유사도 조건을 넘었다 | 받아들이는 조건을 두 랭커의 1위 점수 차이로 바꿨다. 라틴 train 행 11,031개에 손상 여섯 가지를 줘도 바뀐 예측이 없다 |
| `HANJA_READ`가 400행 중 48행을 잘못 바꿈 | 첫 단어가 빠져 짧아진 이름(하나, 삼부)이 한자음으로도 읽혔다 | 랭커의 1위 점수가 0 미만일 때만 바꾸게 했다. 실제 이름 약 4,000행에서 오변경 2개 |
| `IME_MARGIN`이 세 글자 이름 하나를 잘못 바꿈 | 자모만 남은 짧은 이름은 키 읽기가 우연히 다른 선박과 맞았다 | 키가 네 글자 미만이면 더 큰 점수 차를 요구한다 |
| 분해형 유니코드(NFD)로 적힌 한글 이름이 라틴 쪽 검색으로 넘어감 | 자모가 따로 저장된 한글은 음절 범위에 들지 않는다 | 추론 맨 앞에서 NFC로 다시 조합하고, 사전 실행에 NFD 입력을 넣었다 |

## 9. 결과

<p align="center">
  <img src="docs/assets/public-breakdown.png" alt="Public 한글 정확도와 라틴 정확도를 제출 일곱 개에 걸쳐 그린 꺾은선 그래프. 라틴은 v8 0.881에서 v14h 0.972(3,568행 중 3,469행)로 오른 뒤 그대로이고, 한글은 0.805에서 v14h 0.861(532행 중 458행)을 거쳐 v16k 0.889(473행)로 올랐다. 위쪽 회색 선은 그룹 교차검증의 한글 0.995, 라틴 0.999이다" width="900"><br>
  <sub>점수를 정답 수로 푼 Public 정확도. 라틴 행은 손상 사본 학습으로 대부분 해결됐다. 한글 행은 v10n 이후 움직이지 않다가 언어 모델 읽기를 켠 v16k에서 15행 올랐다.</sub>
</p>

| 지표 | 값 |
|---|---|
| Public 최고 점수 | 0.91404 (마지막 제출 v16k). 그 전까지는 0.8943075879 (v14h, v15m) |
| 첫 제출 | 0.7947 (v1) |
| Public 한글 정확도 | 473 / 532 = 0.889 (v15m은 458, v8은 428) |
| Public 라틴 정확도 | 3,469 / 3,568 = 0.972 (v8은 3,144) |
| 그룹 교차검증 (처음 보는 선박) | 0.996, 한글 0.995, 라틴 0.999 |
| 채점된 제출 | 모델 15개와 probe |
| Private 점수 | 0.84328 (최종 제출 v16k) |
| 최종 순위 | 저장소에 기록 없음 |

v16k 점수는 리더보드에 보이는 소수 다섯 자리까지만 남아 있다. `LM_READ`는 한글이 든 이름만 바꾸므로 라틴 정답을 v15m의 3,469행으로 두면, 이 점수에 맞는 한글 정답 수는 473행 하나다.

가설마다 제출 하나로 판정했다.

| 가설 | 만든 것 | 제출 | 판정 |
|---|---|---|---|
| 평가 기록의 톤수는 믿기 어렵다 | 톤수를 흔든 학습 사본 | v4 | 기각. 0.8080에서 0.7695 |
| 이름 일부만 적힌 기록이 있다 | 단어 수준 검색, 첫 단어를 뺀 사본 | v6 | 채택. 0.8204 |
| 이름 오타가 train보다 많고 톤수도 느슨하다 | 넓은 검색, 이름과 톤수를 망가뜨린 사본 | v10n | 채택. 0.8931, 라틴 정답 3,144행에서 3,455행 |
| 톤수를 더 믿어야 한다 | 사본의 톤수를 더 자주 그대로 둠 | v10t | 라틴만 채택. 라틴 14행 증가, 한글 2행 감소 |
| 한글 이름에 음절 단위 생성기 편집이 있다 | 그 편집을 넣은 한글 사본 | v11t | 기각. 한글 3행 감소 |
| 자모 단위 오타가 있다 | `JAMO_KEYS` | v10q | 평가 데이터에 없음. v10n과 끝자리까지 같음 |
| 한글 자판으로 친 영문 이름이 있다 | `IME_DECODE` | v10q | 평가 데이터에 없음 |
| 기록의 톤수가 한글 오답을 만든다 | 한글 사본의 큰 톤수 손상, 전체 이름 검색 | v10ht | 기각. 한글 3행 감소 |
| 중국·일본 선명을 한자음으로 적었다 | `HANJA_READ` | v14h | 고쳐진 행 없음 |
| 영문이 섞인 한글 이름이 있다 | `MIXED_LATIN` | v15m | 평가 데이터에 없음. v14h와 끝자리까지 같음 |
| 이름이 쓸모없는 행은 톤수로 골라야 한다 | 무의미한 이름의 한글 사본 | v15g | 기각. 한글 2행 감소 |
| 이름의 뜻을 옮긴 기록이 있다 | `LM_READ` | v16k | 점수 상승. 0.8943에서 0.9140, 한글 정답 458행에서 473행. 고쳐진 행이 뜻을 옮긴 이름인지 철자가 깨진 이름인지는 점수로 가를 수 없음 |

남은 오답은 한글 59행과 라틴 99행이다. v10n의 한글 오답 74행은 대부분 정답이 3순위 아래에 있거나 후보에 없었고, 평가 한글 행 가운데 이름만으로 맞는 행은 361개(0.679)였다. 한글 기록 일부가 발음 키로는 읽히지 않는 방식으로 적혀 있다고 보고 읽기를 하나씩 붙였고, 그중 언어 모델 읽기만 정답을 늘렸다(15행). 남은 59행이 어떻게 적힌 이름인지는 확인하지 못했다. 버전별 숫자와 날짜별 판단은 [docs/experiment-log.md](docs/experiment-log.md)에 있다.

## 10. 빠른 시작

```bash
# 평가 서버와 같은 버전
python3.11 -m venv .venv && source .venv/bin/activate
pip install pandas==2.0.3 numpy==1.26.4 lightgbm==4.6.0 rapidfuzz==3.14.3

# 대회 페이지에서 받은 train.csv, vessel_catalog.csv를 data/에 둔다 (재배포 금지라 저장소에 없음)

# 한 폴드 교차검증과 스트레스 모드
python tools/train.py --cv --split-seeds 1 --max-folds 1 \
    --stress miss u15 hspell2 dropfirst --stress-latin u15 lgen4 trunc --latin-cap 600

# 최종 랭커 학습: submit/model/에 ranker_*.txt, tables.json, settings.json을 쓴다
python tools/train.py --final

# zip으로 묶고 가짜 서버 폴더에서 여덟 번 실행
python tools/package.py --name v1 --smoke

# 완성된 zip의 손상 지문
python tools/fingerprint.py dist/submit_v1.zip --modes clean hspell2 jgen3 dropfirst hspell2+u15

# 진단 제출 만들기 (라틴 행만 답하는 제출)
python tools/probe.py --base dist/submit_v1.zip --mode latin_only --name probe_latin_v1
```

2026-12-09에 위 버전으로 한 폴드 교차검증, `package.py --smoke`, `fingerprint.py`를 다시 돌려 동작을 확인했다. 사전 실행과 지문은 제출했던 v15m의 모델 파일로 돌렸고, `--final` 학습과 `probe.py`는 다시 돌리지 않았다. `HANJA_READ`에는 [`tools/build_hanja.py`](tools/build_hanja.py)가 만드는 `hanja.json`이, `LM_READ`에는 GPU와 모델 가중치가 필요하다. 옵션은 [docs/tools.md](docs/tools.md)에 있다.

## 11. 리포지토리 구조

```
submit/                 제출 zip에 그대로 들어가는 내용
  script.py             추론 진입점
  requirements.txt      서버 기본 패키지만 쓰므로 비어 있음
  model/
    vlib.py             정규화, 발음 키, 후보 검색, 쌍 특징 (학습과 추론 공용)
    lmread.py           언어 모델 읽기 (LM_READ)
    settings.json       랭커를 학습할 때 쓴 검색 설정
    views.json          랭커 파일, 맡는 행, 빼는 특징
tools/
  train.py              그룹 교차검증, 스트레스 모드, 손상 사본, 최종 학습
  package.py            zip 묶기와 사전 실행
  probe.py              진단 제출 변환
  fingerprint.py        손상 지문
  build_hanja.py        한자음 표 생성
  lm_read.py, lm_eval.py, build_lm_shots.py, package_lm.py   언어 모델 도구
docs/
  method.md             방법 상세
  experiment-log.md     버전별 결과와 날짜별 경과
  tools.md              도구 옵션
  assets/               README 그림
  assets/src/           그림을 만든 스크립트, 집계 숫자, 실행 로그
```

`data/`, `dist/`, `work/`, 학습한 랭커(`ranker_*.txt`), `tables.json`, `lm_shots.json`, 모델 가중치는 `.gitignore`에 있다.

## 12. 문서 지도

| 문서 | 내용 |
|---|---|
| [docs/method.md](docs/method.md) | 라틴·한글 이름 처리, 읽기 스위치의 조건과 임계값, 스트레스 모드 전체, 랭커 |
| [docs/experiment-log.md](docs/experiment-log.md) | 버전 28개의 교차검증·스트레스·Public 결과 표와 날짜별 판단 |
| [docs/tools.md](docs/tools.md) | `train.py`, `package.py`, `probe.py`, `fingerprint.py`, 언어 모델 도구의 옵션 |
| [docs/assets/src/README.md](docs/assets/src/README.md) | README 그림 17장을 다시 만드는 방법 |

## 13. 한계와 다음 단계

- 최종 제출의 Private 점수 0.84328은 Public 0.91404보다 약 7점 낮다. 대회 안내에 따르면 Public은 평가 대상의 일부(기존 평가 데이터 3,000건 포함)이고 Private는 Public을 포함한 전체이므로, Public에 들지 않은 행에서 훨씬 많이 틀렸다는 뜻이다. 진단 제출은 Public 점수만 풀 수 있어서, 그 행들이 어떻게 다르게 적혀 있었는지는 재지 못했다.
- Public 0.914는 상위권과 거리가 멀다. 대회 중에 확인한 리더보드는 1위가 0.98549였고 0.947 이상인 팀이 100팀을 넘었다. 많은 팀이 이미 다루는 흔한 표기를 이 파이프라인이 놓치고 있다는 뜻이고, 그것이 무엇인지는 대회가 끝날 때까지 확정하지 못했다.
- 한글 오답의 원인은 일부만 확인했다. 자모 오타, 자판 오입력, 한자음, 영문 혼합은 제출로 기각했고, 언어 모델 읽기(v16k)가 74행 중 15행을 고쳤다. 이 읽기는 노트북 평가에서 뜻을 옮긴 이름과 철자가 깨진 이름을 함께 올렸으므로, 고쳐진 15행이 어느 쪽인지는 알 수 없다. 남은 59행의 표기도 모른다.
- v16k의 한글·라틴 정답 수는 probe로 잰 값이 아니다. 라틴 예측이 v15m과 같다고 놓고 다섯 자리 점수에서 푼 값이다.
- 손상 행으로 잰 값은 랭커가 학습한 선박에서 나온 것이라 실제보다 높다. 버전끼리 비교하는 용도이고 리더보드 점수의 추정치로는 쓸 수 없다.
- train 정답에는 500톤 미만 선박이 사실상 없는데 평가 데이터에는 있다(`small_vessels` probe). 소형선은 톤수 구간이 붐벼서 이름이 읽히지 않으면 고르기 어렵다.
- 다음에 해 볼 것은 카탈로그 이름의 한글 표기를 언어 모델로 미리 만들어 두고 한글끼리 비교하는 방법이다. 대회 게시판에서 상위권 참가자가 물었던 접근이고, `LM_READ`와 달리 추론 때 모델을 돌리지 않아도 된다.
