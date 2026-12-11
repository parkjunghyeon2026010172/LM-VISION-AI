# 실행 검증 기록

- Python 3.13.5, NumPy 2.3.5, SciPy 1.17.0, scikit-learn 1.8.0 / Linux
- `python -m unittest discover -s tests -v`: 7개 통과.
- HTTP 분석 API: 정상, 불규칙, 막힘 모사, 실제 CSV 읽기 및 잘못된 CSV 오류 응답 확인.
- Chromium UI 테스트: 초기 정상, 불규칙 모사, 막힘 모사, AI 탭, 검증 탭, 분석 CSV 다운로드, CSV 업로드, 잘못된 입력 오류 표시 확인.
- 테스트 환경에서 브라우저의 로컬 주소 직접 탐색이 관리자 정책으로 제한되어, 실제 HTML/CSS/JS를 Chromium 테스트 페이지에 로드하고 분석 요청을 실제 로컬 HTTP 서버로 전달하는 테스트 하네스를 사용했다. Windows에서 배치 파일 실행과 일반 브라우저 직접 접속은 사용자가 확인해야 한다.
- 독립 가상 시험: Isolation Forest TP=40, TN=17, FP=3, FN=0. 압력 기울기 기준 TP=40, TN=16, FP=4, FN=0. 가상 실험 성능일 뿐 실제 반응기 검증 아님.
