"""Synthetic-data research prototype; not a reactor safety system."""
import csv, io, functools
import numpy as np
from scipy import signal
from sklearn.ensemble import IsolationForest
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

FS = 1000
DURATION = 12
WINDOW_S = 2
RUN_THRESHOLD = 0.4
MAX_ROWS = 250000
CONDITIONS = ('normal','unstable','blocked')
FEATURE_NAMES = ['acoustic_rms_v','dominant_hz','spectral_entropy','pressure_std_kpa','pressure_slope_kpa_s']
COLS = ['time_s','acoustic_v','pressure_kpa']

def simulate(condition='normal', seed=42, duration=DURATION, fs=FS):
    """Illustrative, not a physical model. Temperature and flow are metadata only."""
    if condition not in CONDITIONS: raise ValueError('Unknown simulation condition')
    rng = np.random.default_rng(seed)
    t=np.arange(int(duration*fs))/fs
    f0=rng.uniform(75,95)
    # synthetic bubble burst envelope and sensor noise; no physical calibration
    interval=rng.uniform(.33,.52)
    centers=np.arange(.1,duration,interval)+rng.normal(0,.025,int(np.ceil((duration-.1)/interval)))
    env=np.full_like(t,.04)
    for c in centers:
        env+=rng.uniform(.25,.55)*np.exp(-.5*((t-c)/.035)**2)
    a=env*np.sin(2*np.pi*f0*t)+.035*rng.normal(size=len(t))
    p0=rng.uniform(29,31)
    p=p0+.10*np.sin(2*np.pi*(1/interval)*t)+.025*rng.normal(size=len(t))+rng.uniform(-.018,.018)*t
    if condition=='unstable':
        env=np.full_like(t,.08)
        for c in rng.uniform(0,duration,int(duration*4.5)):
            env+=rng.uniform(.25,.9)*np.exp(-.5*((t-c)/rng.uniform(.012,.08))**2)
        a=env*(.7*np.sin(2*np.pi*rng.uniform(115,155)*t)+.45*np.sin(2*np.pi*210*t))+.09*rng.normal(size=len(t))
        p=p0+.30*np.sin(2*np.pi*.8*t)+.19*np.sin(2*np.pi*3.1*t)+.08*rng.normal(size=len(t))
    elif condition=='blocked':
        a=.6*a+.13*np.sin(2*np.pi*25*t)+.035*rng.normal(size=len(t))
        p=p0+rng.uniform(.32,.65)*t+.08*np.sin(2*np.pi*1.8*t)+.035*rng.normal(size=len(t))
    return t,a,p

def as_csv(t,a,p):
    out=io.StringIO(); w=csv.writer(out,lineterminator='\n');w.writerow(COLS)
    w.writerows((f'{x:.9f}',f'{y:.7f}',f'{z:.7f}') for x,y,z in zip(t,a,p))
    return out.getvalue()

def parse_csv(text):
    try:
        rd=csv.DictReader(io.StringIO(text.lstrip('\ufeff')))
        if not rd.fieldnames or not all(c in rd.fieldnames for c in COLS):
            raise ValueError('CSV에 time_s, acoustic_v, pressure_kpa 열이 필요합니다.')
        rows=[]
        for i,r in enumerate(rd):
            if i>=MAX_ROWS: raise ValueError(f'최대 {MAX_ROWS:,}행까지 지원합니다.')
            try: rows.append([float(r[c]) for c in COLS])
            except (TypeError,ValueError): raise ValueError(f'CSV {i+2}행: 누락되거나 숫자가 아닌 값이 있습니다.')
        arr=np.asarray(rows,dtype=float)
    except csv.Error as e: raise ValueError('CSV 형식을 확인하세요.') from e
    if len(arr)<100 or arr.ndim!=2 or not np.isfinite(arr).all(): raise ValueError('100행 이상의 유한한 수치 데이터가 필요합니다.')
    t,a,p=arr.T
    if np.max(np.abs(a))>1e6 or np.max(np.abs(p))>1e6: raise ValueError('신호 크기 또는 단위를 확인하세요 (허용 절댓값 1e6 이하).')
    dt=np.diff(t)
    if np.any(dt<=0): raise ValueError('time_s는 중복 없이 오름차순이어야 합니다.')
    med=np.median(dt)
    if np.max(np.abs(dt-med))/med>.02: raise ValueError('샘플 간격이 일정하지 않습니다. 2% 이내 균일 샘플링 후 다시 입력하세요.')
    fs=1/med
    if fs<49.99 or fs>100001: raise ValueError('지원 샘플링 주파수: 50–100,000 Hz.')
    if len(t)<round(fs*WINDOW_S): raise ValueError('2초 이상의 데이터가 필요합니다.')
    return t-t[0],a,p,fs

def get_fft(a,fs):
    x=signal.detrend(np.asarray(a)); w=np.hanning(len(x)); y=np.abs(np.fft.rfft(x*w))*2/max(w.sum(),1)
    y[0]=0
    if len(x)%2==0: y[-1]*=.5
    return np.fft.rfftfreq(len(x),1/fs),y

def feature_window(a,p,fs):
    x=signal.detrend(a)
    rms=np.sqrt(np.mean(x*x))
    f,y=get_fft(a,fs)
    q=y*y; q=q/max(q.sum(),1e-30)
    entropy=-np.sum(q*np.log(np.maximum(q,1e-30)))/np.log(max(len(q),2))
    tp=np.arange(len(p))/fs
    slope=float(np.dot(tp-tp.mean(),p-p.mean())/max(np.sum((tp-tp.mean())**2),1e-30))
    return np.array([rms,f[np.argmax(y)] if np.max(y)>1e-12 else 0,entropy,np.std(p),slope],dtype=float)

def extract_features(a,p,fs):
    n=round(fs*WINDOW_S)
    starts=list(range(0,len(a)-n+1,n))
    if not starts: raise ValueError('2초 이상의 데이터가 필요합니다.')
    return np.array([feature_window(a[i:i+n],p[i:i+n],fs) for i in starts]),np.array(starts)/fs

def simulate_features(condition,seed):
    _,a,p=simulate(condition,seed)
    return extract_features(a,p,FS)[0]

def run_prediction(model, threshold, X):
    scores=-model.score_samples(X)
    flags=scores>threshold
    return bool(np.mean(flags)>=RUN_THRESHOLD),scores,flags

@functools.lru_cache(maxsize=1)
def fit_model():
    # Independent full-run seeds, fixed deterministic training/calibration/test partitions.
    train=np.vstack([simulate_features('normal',i) for i in range(100,140)])
    cal=np.vstack([simulate_features('normal',i) for i in range(200,220)])
    model=IsolationForest(n_estimators=150,random_state=23,contamination='auto',n_jobs=1).fit(train)
    threshold=float(np.quantile(-model.score_samples(cal),.95))
    baseline_threshold=float(np.quantile(np.abs(cal[:,4]),.95))
    y=[]; yp=[]; yb=[]; cases=[]
    for j,condition in enumerate(CONDITIONS):
        for seed in range(300+j*30,320+j*30):
            X=simulate_features(condition,seed)
            pred,scores,flags=run_prediction(model,threshold,X)
            base=bool(np.mean(np.abs(X[:,4])>baseline_threshold)>=RUN_THRESHOLD)
            y.append(int(condition!='normal'));yp.append(int(pred));yb.append(int(base))
            cases.append({'scenario':condition,'seed':seed,'truth':int(condition!='normal'),'ai_prediction':int(pred),'baseline_prediction':int(base)})
    def metrics(p):
        return {'accuracy':float(accuracy_score(y,p)), 'precision':float(precision_score(y,p,zero_division=0)), 'recall':float(recall_score(y,p,zero_division=0)), 'f1':float(f1_score(y,p,zero_division=0)), 'confusion':confusion_matrix(y,p,labels=[0,1]).tolist()}
    eval_data={'ai':metrics(yp),'baseline':metrics(yb),'training_runs':40,'calibration_runs':20,'test_runs':60,'test_normal':20,'test_abnormal':40,'cases':cases,'threshold':threshold,'baseline_threshold':baseline_threshold,'window_s':WINDOW_S,'run_threshold':RUN_THRESHOLD,'note':'All runs are synthetic, not reactor validation.'}
    return model,threshold,baseline_threshold,eval_data,np.median(train,axis=0),np.maximum(np.quantile(train,.75,axis=0)-np.quantile(train,.25,axis=0),1e-8)

def downsample(x,y,maxn=1500):
    # preserve extrema within bins, rather than simply dropping samples
    if len(x)<=maxn:return {'x':x.tolist(),'y':y.tolist()}
    edges=np.linspace(0,len(x),maxn//2+1,dtype=int)
    ids=[]
    for lo,hi in zip(edges[:-1],edges[1:]):
        chunk=y[lo:hi]; ids.extend(sorted(set([lo+int(np.argmin(chunk)),lo+int(np.argmax(chunk))])))
    return {'x':x[ids].tolist(),'y':y[ids].tolist()}

def analyze(t,a,p,fs,source,metadata=None,include_raw=False):
    model,threshold,bt,evaluation,center,iqr=fit_model()
    X,starts=extract_features(a,p,fs)
    pred,scores,flags=run_prediction(model,threshold,X)
    baseline=bool(np.mean(np.abs(X[:,4])>bt)>=RUN_THRESHOLD)
    f,y=get_fft(a,fs); peak=float(f[np.argmax(y)]) if np.max(y)>1e-12 else 0.
    nperseg=min(len(a),256); ft,ts,spec=signal.stft(signal.detrend(a),fs,nperseg=nperseg,noverlap=nperseg//2,boundary=None,padded=False)
    # restrict payload, retain real coordinates; spectrogram dB referenced to 1 V
    fi=np.linspace(0,len(ft)-1,min(96,len(ft)),dtype=int); ti=np.linspace(0,len(ts)-1,min(180,len(ts)),dtype=int)
    db=20*np.log10(np.maximum(np.abs(spec[np.ix_(fi,ti)]),1e-9)); vmax=float(np.max(db)); vmin=vmax-60
    features=[]
    for start,row,score,flag in zip(starts,X,scores,flags):
        features.append({'start_s':float(start),'end_s':float(start+round(fs*WINDOW_S)/fs),**{k:float(v) for k,v in zip(FEATURE_NAMES,row)},'anomaly_score':float(score),'anomaly':int(flag)})
    med=np.median(X,axis=0); dev=np.abs((med-center)/iqr)
    comparison=[{'feature':k,'median':float(m),'normal_median':float(c),'normal_iqr':float(q),'deviation_iqr':float(d)} for k,m,c,q,d in zip(FEATURE_NAMES,med,center,iqr,dev)]
    notes=['가상 데이터 기반 모델입니다. 실제 반응기 고장 판정, 기포 크기·속도 측정 또는 안전 제어에 사용할 수 없습니다.','온도·가스 유량 등은 기록용 메타데이터이며 시뮬레이션/모델에 영향을 주지 않습니다.']
    if source=='uploaded': notes.append('업로드 데이터는 미검증입니다. 가상 데이터 기반 기준과의 차이만 표시하며 물리적 이상운전 여부를 보증하지 않습니다.')
    if abs(fs-FS)>1: notes.append('학습 데이터는 1,000 Hz입니다. 다른 샘플링 주파수에서 점수 비교의 신뢰도는 검증되지 않았습니다.')
    ignored=len(a)-len(X)*round(fs*WINDOW_S)
    if ignored: notes.append(f'마지막 불완전 구간 {ignored}개 샘플은 AI 판정에서 제외했습니다.')
    return {'source':source,'metadata':metadata or {},'sample_rate_hz':float(fs),'samples':len(a),'duration_s':float(len(a)/fs),'dominant_hz':peak,'mean_pressure_kpa':float(np.mean(p)),'pressure_slope_kpa_s':float(feature_window(a,p,fs)[4]),'acoustic_rms_v':float(feature_window(a,p,fs)[0]),'is_anomaly':pred,'baseline_anomaly':baseline,'anomaly_fraction':float(np.mean(flags)),'median_score':float(np.median(scores)),'threshold':threshold,'baseline_threshold':bt,'features':features,'comparison':comparison,'notes':notes,'time_acoustic':downsample(t,a),'time_pressure':downsample(t,p),'fft':downsample(f,y),'spectrogram':{'t':ts[ti].tolist(),'f':ft[fi].tolist(),'db':db.tolist(),'vmin':vmin,'vmax':vmax},'evaluation':evaluation, 'raw_csv':as_csv(t,a,p) if include_raw else None}
