# LM-VISION AI

**AI 기반 용융 주석 버블 컬럼 반응기의 센서 신호 자동 분석 및 이상 패턴 탐지**

메탄 열분해용 액체금속 반응기의 내부를 직접 관찰하기 어려운 문제에서 출발했다. 음향·압력 신호를 CSV로 받아 신호처리 및 머신러닝 분석을 자동화하고, 정상 기준과 다른 신호 구간을 시각화하는 연구용 프로토타입이다.

현재 제공되는 예시는 모두 **합성 데이터**이다. 온도·가스 유량·가스 종류는 기록용이며 실제 반응기 물리 모델이나 센서 연결은 구현하지 않았다. 실제 막힘·기포 크기·유속·메탄 전환율을 진단하거나 안전 제어에 사용할 수 없다.

![막힘 모사 화면](docs/dashboard.png)

## 실행 방법

### Windows (가장 쉬운 방법)
1. Python 3.11–3.13이 없으면 [Python 다운로드](https://www.python.org/downloads/)에서 설치한다. 설치 시 PATH 추가 옵션을 선택한다.
2. ZIP을 모두 풀거나 GitHub 저장소 전체를 내려받는다. ZIP 안에서 직접 실행하지 않는다.
3. `START_WINDOWS.bat`를 더블 클릭한다. 최초 실행 시 인터넷을 통해 가상환경과 필요한 패키지를 설치할 수 있다.
4. 자동으로 브라우저가 열린다. 열리지 않으면 주소창에 `http://127.0.0.1:8501`을 입력한다. 실행 중 명령창을 닫지 않는다.
5. 종료는 명령창에서 Ctrl+C. 이후 실행에는 외부 API나 인터넷 연결이 필요하지 않다.

### Windows / macOS / Linux (터미널)
프로젝트 폴더에서 다음 명령을 실행한다.

```bash
python -m venv .venv
```

Windows:

```powershell
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe app.py
```

macOS/Linux (python이 없으면 python3 사용):

```bash
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python app.py
```

기본 포트가 사용 중이면 `python app.py --port 8502`로 실행하고 `http://127.0.0.1:8502`를 열면 된다. 가상환경의 Python을 사용한다.

## 필요한 것
- Python 3.11–3.13 권장, 최신 일반 웹 브라우저
- `requirements.txt`: NumPy, SciPy, scikit-learn (검증된 버전 고정)
- API 키: **필요 없음**. 모든 계산은 로컬 컴퓨터에서 수행된다. 처음 패키지를 설치할 때만 인터넷이 필요하다.
- 실제 센서: 필요 없음. 예시 CSV가 포함되어 있다.

## 시험해 보기

앱에서 시나리오를 선택하고 `분석 실행`을 누른다. 또는 CSV 불러오기를 선택해 `examples/` 아래 파일을 입력한다. 기본 Seed 42 기준:

| 입력 | 기대 결과 | 가상 압력 기울기 (kPa/s, 참고) |
|---|---|---:|
| `examples/normal.csv` / 정상 기포 모사 | 0/6 구간 이상, 가상 정상 기준과 유사 | 0.002 |
| `examples/unstable.csv` / 불규칙 기포 모사 | 6/6 구간 이상, 정상 기준과 다른 신호 | -0.001 |
| `examples/blocked.csv` / 노즐 막힘 모사 | 6/6 구간 이상, 압력 상승 추세 | 0.638 |

1. 신호 분석 탭에서 음향 파형, FFT, 압력 파형, STFT 스펙트로그램을 확인한다.
2. AI 판정 탭에서 2초마다 계산한 이상 점수, 임계값, 추출 특징을 확인한다.
3. 모델 검증 탭에서 독립 가상 시험 데이터의 정확도·정밀도·재현율·F1 및 혼동행렬을 압력 단일 기준과 비교한다.
4. CSV/JSON 또는 그래프 PNG를 내려받는다. 가상 원본 CSV도 내려받을 수 있다. 업로드 원본 파일은 수정하지 않는다.

### CSV 입력 형식

```csv
time_s,acoustic_v,pressure_kpa
0.000000,0.0123,30.014
0.001000,0.0234,30.018
```

위 두 줄은 열 형식 설명용이다. 실제 실행용 CSV는 `examples/`를 이용한다. 입력은 균일한 시간 간격(중앙 간격 대비 2% 이내), 2초 이상, 50–100,000 Hz, 최대 250,000행, 유한한 수치여야 한다. 음향 신호는 V, 압력은 kPa. 학습 데이터는 1,000 Hz이므로 그 외 샘플링 주파수에서 AI 판정은 검증하지 않았다. 업로드 데이터는 미검증으로 표시한다. 마지막 불완전 2초 구간은 AI 분석에서 제외한다.

## 분석 알고리즘 및 데이터 분리

- SciPy/NumPy: detrending, Hann-window FFT, STFT, RMS, 스펙트럼 엔트로피, 압력 표준편차 및 선형 기울기.
- scikit-learn Isolation Forest: 정상 가상 실험 40회(seed 100–139)의 2초 비중첩 구간으로 학습. 별도 정상 20회(seed 200–219)의 이상 점수 95백분위로 구간 임계값 설정. 이상 구간 비율이 40% 이상이면 해당 실험을 이상 패턴으로 표시.
- 테스트: 정상 20회(seed 300–319), 불규칙 기포 20회(seed 330–349), 막힘 모사 20회(seed 360–379). 학습/보정/시험은 실험 단위로 완전히 분리했다.
- 압력 기준 비교: 동일 보정 세트에서 절대 압력 기울기의 95백분위수를 계산, 동일한 40% 구간 판정 규칙으로 실험을 평가.
- 실행 환경에서 모델을 실제로 학습하고 평가한다. 표에 적힌 성능은 테스트 환경의 결과이며 실제 실험 성능은 아니다.

| 지표 | Isolation Forest | 압력 기울기 기준 |
|---|---:|---:|
| 정확도 | 95.0% | 93.3% |
| 정밀도 | 93.0% | 90.9% |
| 재현율 | 100.0% | 100.0% |
| F1 | 96.4% | 95.2% |
| 정상/이상 오판 | 3/0 | 4/0 |

차이는 가상 조건에서만 의미가 있으며 우수성이 검증되었다고 결론 내릴 수 없다. 기본 예시 Seed 42는 시험 집합과도 독립적이다.

## 수업 키워드
- **Dispersion**: 흩어진 음향과 압력 센서 데이터를 공통 시간축 및 특징표로 통합한다.
- **Democratization / Personalization**: 프로그래밍 없이 연구자가 자신의 CSV와 실험 정보를 입력해 분석할 수 있다.
- **Automation**: 신호 처리, 모델 학습, 구간별 이상 점수, 그래프, 검증 지표 및 데이터 내보내기를 자동화한다.

## 재현 및 테스트

```bash
python generate_data.py
python -m unittest discover -s tests -v
```

테스트는 50 Hz 정현파 FFT 검증, Seed 재현성, CSV 읽기, 잘못된 입력 및 불균일 간격 거부, 세 예시 판정, 독립 시험 데이터 검증을 포함한다. `TEST_RESULTS.md` 참고.

## 파일 구조

- `app.py`: 로컬 HTTP 서버 및 분석 API
- `analysis_core.py`: 가상 센서 데이터 생성, 신호 분석, AI 모델 학습 및 판정
- `generate_data.py`: 예시 데이터 생성
- `web/`: 웹 UI 및 그래프 구현
- `examples/`: 합성 예시 3개
- `tests/`: 자동 테스트
- `START_WINDOWS.bat`: Windows 실행 보조 파일
- `requirements.txt`: 실행 패키지

## 참고 자료
- [scikit-learn IsolationForest](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.IsolationForest.html)
- [SciPy signal processing](https://docs.scipy.org/doc/scipy/reference/signal.html)
- [NumPy FFT](https://numpy.org/doc/stable/reference/routines.fft.html)

---
작성자: **[학번 및 이름을 입력하세요]**

과목: 초연결디지털시대 화학공학기술 (Hyper 2026)
