# %% [markdown]
# # LAB3. Ядерные методы и статистическая оценка качества
# Выполняем блоки Павла (данные, исходная модель, калибровка) и Ирины (геометрия ядра, bootstrap).
# Раздел kernel ridge добавлен как связующий расчёт для выполнения калибровки и дальнейшей интеграции с частью Алексея. Это не подтверждение его личного вклада.
# ## Протокол
# Фиксированная стратифицированная подвыборка 1200 объектов. Train/calibration/test = 60/20/20; пять общих CV-fold внутри train. Calibration используется только для калибраторов. Test оцениваем после фиксации всех решений.
# Гипотезы: локальность RBF меняет геометрию; нелинейная модель может улучшить ранжирование; калибровка может изменить вероятностные потери без улучшения AUC. Результат заранее неизвестен.
# Для запуска в Google Colab нужны стандартные numpy, scipy, pandas, matplotlib, scikit-learn и интернет для первой загрузки UCI. Запустить все ячейки последовательно.
# %%
from IPython import get_ipython
if get_ipython() is not None:
    get_ipython().run_line_magic("matplotlib", "inline")
import io, hashlib, platform
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile
from time import perf_counter
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import scipy, sklearn
from scipy.linalg import eigvalsh, solve
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.base import clone
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression
from sklearn.decomposition import KernelPCA
from sklearn.metrics.pairwise import rbf_kernel, euclidean_distances
from sklearn.metrics import roc_auc_score, average_precision_score, log_loss, brier_score_loss, accuracy_score
from threadpoolctl import threadpool_limits
from IPython.display import display, Markdown
thread_limits=threadpool_limits(limits=1)
SEED=42; EPS=1e-6; BOOT_REPEATS=2000
BIN_EDGES=np.linspace(0,1,11)
print({'Python':platform.python_version(),'sklearn':sklearn.__version__,'scipy':scipy.__version__})
plt.rcParams.update({'figure.dpi':110,'axes.grid':True})
# %% [markdown]
# ## 3.2–3.3 Данные — Павел
# MAGIC Gamma Telescope: моделирование регистрации атмосферных ливней. g — гамма-сигнал (1), h — адронный фон (0). Цель не входит в признаки; физические измерения не задают класс детерминированным правилом. Доля классов симуляции не отражает реальный поток частиц; accuracy вспомогательна.
# fLength/fWidth — размеры эллипса изображения; fSize — логарифм суммарного сигнала; fConc/fConc1 — концентрация света; fAsym — асимметрия; fM3Long/fM3Trans — характеристики третьих моментов; fAlpha — угол; fDist — расстояние от центра камеры.
# Для офлайн-запуска в папке data лежит копия; SHA256 сверена с загрузкой UCI в LAB2. Резервное [зеркало](https://github.com/chiaramaccani/MAGIC_Project/blob/main/magic04.data) проверяется той же контрольной суммой.
# Источник: [UCI MAGIC](https://archive.ics.uci.edu/dataset/159/magic+gamma+telescope). Дубликаты удаляются до подвыборки и разбиения.
# %%
FEATURES=['fLength','fWidth','fSize','fConc','fConc1','fAsym','fM3Long','fM3Trans','fAlpha','fDist']
cache=Path('data');cache.mkdir(exist_ok=True);source=cache/'magic04.data'
if not source.exists():
    try:
        with urlopen('https://archive.ics.uci.edu/static/public/159/magic+gamma+telescope.zip',timeout=15) as response:
            payload=ZipFile(io.BytesIO(response.read())).read('magic04.data')
    except (OSError, TimeoutError):
        with urlopen('https://raw.githubusercontent.com/chiaramaccani/MAGIC_Project/main/magic04.data',timeout=30) as response:
            payload=response.read()
    source.write_bytes(payload)
assert hashlib.sha256(source.read_bytes()).hexdigest()=='e9314b7ebd4b4b59a3b3d65f7316663963777b16a46786877651dbbaa640b36a', 'Данные отличаются от проверенной версии UCI'
raw=pd.read_csv(source,header=None,names=FEATURES+['class']);data=raw.drop_duplicates().reset_index(drop=True)
assert not data.isna().any().any() and np.isfinite(data[FEATURES]).all().all()
assert not data.duplicated(FEATURES).any() and set(data['class'])=={'g','h'}
subset,_=train_test_split(np.arange(len(data)),train_size=1200,stratify=data['class'],random_state=SEED)
sample=data.iloc[subset].reset_index(drop=True);X=sample[FEATURES];y=sample['class'].map({'g':1,'h':0}).to_numpy()
train_idx,rest=train_test_split(np.arange(len(y)),test_size=.4,stratify=y,random_state=SEED)
cal_idx,test_idx=train_test_split(rest,test_size=.5,stratify=y[rest],random_state=SEED+1)
assert len(sample)>=800 and X.shape[1]>=5 and min(np.bincount(y))/len(y)>=.1
assert not set(train_idx)&set(cal_idx) and not set(train_idx)&set(test_idx) and not set(cal_idx)&set(test_idx)
assert len(np.unique(np.r_[train_idx,cal_idx,test_idx]))==len(y)
Xtr,Xcal,Xtest=[X.iloc[i] for i in (train_idx,cal_idx,test_idx)];ytr,ycal,ytest=[y[i] for i in (train_idx,cal_idx,test_idx)]
folds=list(StratifiedKFold(5,shuffle=True,random_state=SEED).split(Xtr,ytr))
print('Исходных строк:',len(raw),'удалено дублей:',len(raw)-len(data),'SHA256:',hashlib.sha256(source.read_bytes()).hexdigest())
display(pd.DataFrame([{'part':name,'n':len(idx),'gamma_share':y[idx].mean()} for name,idx in [('train',train_idx),('calibration',cal_idx),('test',test_idx)]]))
# %% [markdown]
# ## 3.4.1 Диагностика — Павел
# Экстремальные значения сдвигают среднее и увеличивают стандартное отклонение: основная масса после standard scaling может сжиматься, а расстояния — зависеть от хвостов. Поэтому проверяем устойчивый масштаб как альтернативу.
# Исследуем хвост и выбросы fLength; таблица охватывает все признаки. Сравниваем два решения одной проблемы: StandardScaler и RobustScaler.
# $z_{std}=(x-\bar x)/s$, $z_{rob}=(x-\mathrm{median})/(Q_{.75}-Q_{.25})$.
# RobustScaler снижает влияние экстремальных значений на оценку центра и масштаба, но не удаляет хвост и не гарантирует лучшего качества. Линейное масштабирование не устраняет асимметрию.
# %%
Xtr.hist(bins=30,figsize=(13,9));plt.suptitle('Распределения всех количественных признаков: только train');plt.tight_layout();plt.show()
q1,q3=Xtr.quantile(.25),Xtr.quantile(.75)
out=((Xtr<q1-1.5*(q3-q1))|(Xtr>q3+1.5*(q3-q1))).mean()
display(pd.DataFrame({'skew':Xtr.skew(),'outlier_share_IQR':out,'min':Xtr.min(),'max':Xtr.max(),'std':Xtr.std()}).round(4))
scalers={'standard':StandardScaler(),'robust':RobustScaler()}
fig,axes=plt.subplots(1,3,figsize=(13,3.5));axes[0].hist(Xtr.fLength,bins=35);axes[0].set_title('fLength: исходный train')
for ax,(name,scaler) in zip(axes[1:],scalers.items()):
    ax.hist(clone(scaler).fit_transform(Xtr)[:,0],bins=35);ax.set_title(name)
plt.tight_layout();plt.show()
print('Асимметрия fLength:',round(Xtr.fLength.skew(),3),'доля вне IQR-границ:',round(out.fLength,3))
# %% [markdown]
# ## 3.4.2 Логистическая модель — Павел
# $p(x)=\sigma(w^Tz+b)$. ROC-AUC оценивает порядок прогнозов, log loss — их вероятностную точность. C=1 фиксирован; сравниваем только обработку. В каждом fold scaler обучается заново.
# Правило до результатов: максимальный средний AUC; при разнице до 0,002 — меньший средний log loss; при равенстве — имя метода. После этого обработка фиксируется.
# %%
rows=[]
for name,scaler in scalers.items():
    for fold,(a,b) in enumerate(folds):
        model=make_pipeline(clone(scaler),LogisticRegression(C=1,max_iter=3000)).fit(Xtr.iloc[a],ytr[a])
        p=model.predict_proba(Xtr.iloc[b])[:,1]
        rows.append({'scaler':name,'fold':fold,'auc':roc_auc_score(ytr[b],p),'loss':log_loss(ytr[b],p)})
baseline_cv=pd.DataFrame(rows)
baseline_summary=baseline_cv.groupby('scaler').agg(auc_mean=('auc','mean'),auc_std=('auc','std'),loss_mean=('loss','mean'),loss_std=('loss','std'))
display(baseline_summary)
near=baseline_summary[baseline_summary.auc_mean>=baseline_summary.auc_mean.max()-.002]
chosen_scaler=near.reset_index().sort_values(['loss_mean','scaler']).iloc[0]['scaler']
preprocessor=clone(scalers[chosen_scaler]).fit(Xtr);Ztr,Zcal=[preprocessor.transform(v) for v in (Xtr,Xcal)]
baseline=make_pipeline(clone(scalers[chosen_scaler]),LogisticRegression(C=1,max_iter=3000)).fit(Xtr,ytr)
baseline_cal=baseline.predict_proba(Xcal)[:,1]
display(Markdown(f'**Выбор обработки:** {chosen_scaler}. У fLength асимметрия {Xtr.fLength.skew():.2f}, доля вне IQR-границ {out.fLength:.1%}: устойчивая оценка масштаба содержательно обоснована. Разность среднего AUC robust−standard: {baseline_summary.loc["robust","auc_mean"]-baseline_summary.loc["standard","auc_mean"]:.4f}; стандартные отклонения по fold показаны в таблице. При близком AUC решение принято по меньшему среднему log loss. Выигрыш мал относительно разброса fold, поэтому универсальное превосходство не утверждаем.'))
# %% [markdown]
# ## 3.5 Геометрия RBF — Ирина
# $k_\gamma(x,z)=\exp(-\gamma\|x-z\|^2)$, $\gamma_0=1/\mathrm{median}_{d_{ij}>0}(d_{ij}^2)$.
# Матрица Грама — попарные сходства. При малом gamma она близка к матрице единиц, при большом — к единичной для различных объектов. Численный ранг зависит от допуска.
# Эффективный ранг $r_{eff}=(\sum\lambda_i)^2/\sum\lambda_i^2$ показывает, по скольким направлениям распределён спектр: от 1 до n для PSD-матрицы. Это не энтропийное определение ранга.
# %%
def reference_gamma(z):
    d=euclidean_distances(z,squared=True);v=d[np.triu_indices(len(z),1)]
    return 1/np.median(v[v>0])
gamma0=reference_gamma(Ztr);geometry=[];geometry_eigenvalues={}
fig,axes=plt.subplots(3,3,figsize=(13,10))
# Репрезентативные 240 объектов включают оба класса; сортировка нужна только изображению.
rep=np.random.default_rng(SEED).choice(len(ytr),240,replace=False);order=rep[np.argsort(ytr[rep])]
for row,factor in enumerate([.1,1,10]):
    K=rbf_kernel(Ztr,gamma=factor*gamma0);eig=eigvalsh(K);tol=len(K)*np.finfo(float).eps*max(eig[-1],1)
    assert np.allclose(K,K.T) and np.allclose(np.diag(K),1) and eig.min()>-10*tol
    geometry_eigenvalues[str(factor)]=eig.copy()
    off=K[np.triu_indices(len(K),1)]
    geometry.append({'factor':factor,'gamma':factor*gamma0,'min_eig':eig[0],'max_eig':eig[-1],'tolerance':tol,'rank':int((eig>tol).sum()),'effective_rank':np.trace(K)**2/np.sum(K*K),'offdiag_mean':off.mean()})
    axes[row,0].imshow(K[np.ix_(order,order)],vmin=0,vmax=1,cmap='viridis');axes[row,0].set_title(f'K: {factor} gamma0, 240 объектов')
    axes[row,1].hist(off,bins=40);axes[row,1].set_title('Внедиагональные сходства')
    axes[row,2].semilogy(np.maximum(eig[::-1],1e-16));axes[row,2].set_title('Спектр по убыванию')
plt.tight_layout();plt.show();geometry=pd.DataFrame(geometry);display(geometry)
print('Медиана ненулевых квадратов расстояний:',1/gamma0,'; gamma0:',gamma0)
print('Эффективный ранг:',geometry.effective_rank.round(2).tolist(),'; среднее сходство:',geometry.offdiag_mean.round(3).tolist())
# %% [markdown]
# Допуск численного ранга: tau = n * eps_machine * max(lambda_max,1); учитываем собственные значения > tau. Значения в таблице относятся к полной train-матрице, не к изображённой подматрице.
# Рост gamma увеличивает локальность: объекты взаимодействуют на меньших расстояниях. Изменения ранга и сходств описывают геометрию, а не определяют оптимальное качество классификации. Крайние предельные матрицы — ориентиры; конечные множители 0,1 и 10 могут не достигать этих пределов.
# ### 3.5.3 Kernel PCA — Ирина
# Центрируем ядро: $K_c=HKH$, $H=I-\mathbf1\mathbf1^T/n$. Координаты train равны $v_j\sqrt{\lambda_j}$. KernelPCA центрирует ядро самостоятельно. Цвета классов — для интерпретации; gamma по картинке не выбираем.
# %%
fig,axes=plt.subplots(1,3,figsize=(13,3.7))
for ax,factor in zip(axes,[.1,1,10]):
    coords=KernelPCA(n_components=2,kernel='rbf',gamma=factor*gamma0,eigen_solver='arpack',random_state=SEED).fit_transform(Ztr)
    ax.scatter(coords[:,0],coords[:,1],c=ytr,s=10,cmap='coolwarm',alpha=.6);ax.set(title=f'{factor} gamma0',xlabel='KPCA 1',ylabel='KPCA 2')
    ax.legend(handles=[Line2D([],[],marker='o',linestyle='',color=plt.cm.coolwarm(0.),label='h: фон (0)'),Line2D([],[],marker='o',linestyle='',color=plt.cm.coolwarm(1.),label='g: сигнал (1)')],fontsize=8)
plt.tight_layout();plt.show()
# %% [markdown]
# ## 3.6 Связующий расчёт kernel ridge — для интеграции с частью Алексея
# $(K_\gamma+\lambda I)\alpha=y$, $s(x)=k_\gamma(x,X)\alpha$. Решаем систему без явного обращения. Score не обязан быть вероятностью.
# Сетка: множители gamma 0,1; 1; 10; lambda 1e-5; 1e-3; 0,1; 1; 100. В каждом fold scaler и gamma0 вычисляются только по обучающей части. Подбираем безразмерный множитель gamma0 и lambda; после выбора пересчитываем gamma0 на всём train.
# fit_s суммирует обработку, оценку масштаба, построение train/validation-ядер и решение; solve_s — только решение. Общие операции кешируются между lambda, поэтому сумма fit_s не равна фактическому времени всей сетки.
# Основной критерий — средний AUC. До результатов фиксируем: в пределах 0,002 от максимума предпочесть большую lambda, затем меньший множитель gamma. В таблице отдельно показаны fit_s и solve_s.
# %%
factors=[.1,1,10];lambdas=[1e-5,1e-3,.1,1,100];rows=[]
for fold,(a,b) in enumerate(folds):
    prep_start=perf_counter()
    prep=clone(scalers[chosen_scaler]).fit(Xtr.iloc[a]);za,zb=prep.transform(Xtr.iloc[a]),prep.transform(Xtr.iloc[b]);g0=reference_gamma(za)
    prep_s=perf_counter()-prep_start
    for factor in factors:
        kernel_start=perf_counter()
        K=rbf_kernel(za,gamma=factor*g0);Kb=rbf_kernel(zb,za,gamma=factor*g0)
        kernel_s=perf_counter()-kernel_start
        for lam in lambdas:
            start=perf_counter();alpha=solve(K+lam*np.eye(len(K)),ytr[a],assume_a='pos');elapsed=perf_counter()-start
            rows.append({'fold':fold,'factor':factor,'lambda':lam,'auc':roc_auc_score(ytr[b],Kb@alpha),'solve_s':elapsed,'fit_s':prep_s+kernel_s+elapsed})
search=pd.DataFrame(rows)
search_summary=search.groupby(['factor','lambda']).agg(auc_mean=('auc','mean'),auc_std=('auc','std'),solve_s=('solve_s','mean'),fit_s=('fit_s','mean')).reset_index();display(search_summary)
near=search_summary[search_summary.auc_mean>=search_summary.auc_mean.max()-.002]
winner=near.sort_values(['lambda','factor'],ascending=[False,True]).iloc[0]
best_factor=float(winner.factor);best_lambda=float(winner['lambda']);best_gamma=best_factor*gamma0
pivot=search_summary.pivot(index='factor',columns='lambda',values='auc_mean')
fig,ax=plt.subplots(figsize=(8,3));im=ax.imshow(pivot,aspect='auto');fig.colorbar(im,ax=ax,label='CV ROC-AUC')
ax.set_xticks(range(5),lambdas);ax.set_yticks(range(3),factors);ax.set(xlabel='lambda',ylabel='gamma / gamma0')
for i in range(3):
    for j in range(5):ax.text(j,i,f'{pivot.iloc[i,j]:.3f}',ha='center',va='center',color='white')
plt.tight_layout();plt.show()
K=rbf_kernel(Ztr,gamma=best_gamma);alpha=solve(K+best_lambda*np.eye(len(K)),ytr,assume_a='pos')
train_score=K@alpha;cal_score=rbf_kernel(Zcal,Ztr,gamma=best_gamma)@alpha;eig=eigvalsh(K)
model_diagnostics=pd.Series({'gamma':best_gamma,'factor':best_factor,'lambda':best_lambda,'cond_K':eig[-1]/eig[0] if eig[0]>0 else np.inf,'min_eig_K':eig[0],'max_eig_K':eig[-1],'min_eig_regularized':eig[0]+best_lambda,'max_eig_regularized':eig[-1]+best_lambda,'cond_regularized':(eig[-1]+best_lambda)/(eig[0]+best_lambda),'alpha_norm':np.linalg.norm(alpha),'train_auc':roc_auc_score(ytr,train_score),'cv_auc':winner.auc_mean,'train_score_min':train_score.min(),'train_score_max':train_score.max(),'cal_score_min':cal_score.min(),'cal_score_max':cal_score.max(),'train_outside01':np.mean((train_score<0)|(train_score>1)),'cal_outside01':np.mean((cal_score<0)|(cal_score>1))});display(model_diagnostics)
assert np.allclose((K+best_lambda*np.eye(len(K)))@alpha,ytr,atol=1e-7)
# %% [markdown]
# ## 3.7 Калибровка — Павел
# Platt: $p(s)=\sigma(as+b)$, параметры минимизируют log loss только на calibration. Ограничиваем a≥0, чтобы не переворачивать порядок. Isotonic — неубывающая ступенчатая функция. На небольшом calibration гибкая isotonic может быть чрезмерно уверенной.
# Исходный $p_{raw}=\min(1-\epsilon,\max(\epsilon,s))$, epsilon=1e-6: это защита, не калибровка. Для log loss все вероятности ограничиваем тем же epsilon. В основной таблице AUC и PR-AUC каждого варианта вычисляются по соответствующему прогнозу: p_raw, Platt, isotonic. Дополнительно показываем AUC исходного score, чтобы отделить эффект ограничения от калибровки.
# Заранее фиксируем 10 равных интервалов ECE, порог 0,5, 2000 bootstrap-повторов, percentile-интервалы 95%. Основная разность AUC: p_raw − Logistic; ядерный вариант не выбирается по test.
# %%
def objective(ab):
    z=ab[0]*cal_score+ab[1];return np.mean(np.logaddexp(0,z)-ycal*z)
result=minimize(objective,[1.,0.],method='L-BFGS-B',bounds=[(0,None),(None,None)])
assert result.success,result.message
platt_a,platt_b=result.x;isotonic=IsotonicRegression(out_of_bounds='clip').fit(cal_score,ycal)
print('Platt a,b:',platt_a,platt_b,'Calibration n:',len(ycal))
assert objective(result.x)<=objective(np.array([1.,0.]))+1e-8
# Теперь все решения зафиксированы: впервые вычисляем и оцениваем test.
Ztest=preprocessor.transform(Xtest);test_score=rbf_kernel(Ztest,Ztr,gamma=best_gamma)@alpha
predictions={'Logistic':baseline.predict_proba(Xtest)[:,1],'Raw KRR':np.clip(test_score,EPS,1-EPS),'Platt':expit(platt_a*test_score+platt_b),'Isotonic':isotonic.predict(test_score)}
rank_scores=predictions.copy()
print('AUC исходного score:',roc_auc_score(ytest,test_score),'AUC p_raw:',roc_auc_score(ytest,predictions['Raw KRR']))
def reliability(y,p):
    ids=np.minimum(np.searchsorted(BIN_EDGES,p,side='right')-1,9);rows=[]
    for k in range(10):
        mask=ids==k;n=int(mask.sum());rows.append({'bin':k,'n':n,'mean_prob':p[mask].mean() if n else np.nan,'positive_rate':y[mask].mean() if n else np.nan})
    return pd.DataFrame(rows)
def metrics(y,p,score):
    r=reliability(y,p)
    return {'ROC-AUC':roc_auc_score(y,score),'PR-AUC (AP)':average_precision_score(y,score),'log_loss':log_loss(y,np.clip(p,EPS,1-EPS),labels=[0,1]),'Brier':brier_score_loss(y,p),'accuracy':accuracy_score(y,p>=.5),'ECE':np.nansum(r.n*np.abs(r.mean_prob-r.positive_rate))/len(y)}
metric_table=pd.DataFrame({name:metrics(ytest,p,rank_scores[name]) for name,p in predictions.items()}).T;display(metric_table)
fig,axes=plt.subplots(1,2,figsize=(12,4));counts={}
for name,p in predictions.items():
    r=reliability(ytest,p);counts[name]=r.n.to_numpy();axes[0].plot(r.mean_prob,r.positive_rate,'o-',label=name);axes[1].plot(range(10),r.n,'o-',label=name)
axes[0].plot([0,1],[0,1],'k--');axes[0].set(xlabel='Средняя вероятность',ylabel='Частота класса 1',title='Reliability diagram');axes[0].legend()
axes[1].set(xlabel='Интервал 0..9',ylabel='Число объектов',title='Наполняемость интервалов');axes[1].legend();plt.tight_layout();plt.show()
display(pd.DataFrame(counts,index=[f'{BIN_EDGES[i]:.1f}–{BIN_EDGES[i+1]:.1f}' for i in range(10)]))
display(Markdown('**Интерпретация:** '+ '; '.join(f'{name}: AUC {metric_table.loc[name,"ROC-AUC"]:.4f}, log loss {metric_table.loc[name,"log_loss"]:.4f}, Brier {metric_table.loc[name,"Brier"]:.4f}, ECE {metric_table.loc[name,"ECE"]:.4f}' for name in predictions)+'. Сопоставляем эти числа с наполнением интервалов; улучшения калибровки не объявляем только по одному показателю.'))
# %% [markdown]
# PR-AUC здесь определена как average precision (ступенчатая площадь), а не трапецеидальная интерполяция. Строго возрастающее преобразование сохраняет AUC; isotonic и ограничение p_raw могут создавать связи. AUC исходного score выведен отдельно, основная таблица использует вероятности каждого варианта. Log loss и Brier зависят от самих вероятностей. Меньшая потеря не доказывает идеальную калибровку: она отражает также разделяющую способность. ECE зависит от интервалов и их наполнения.
# ## 3.8 Парный стратифицированный bootstrap — Ирина
# Внутри каждого test-класса выбираем с возвращением столько же объектов, сколько было. Одни индексы применяем ко всем моделям. Интервалы — 2,5-й и 97,5-й процентили. Модели не переобучаются.
# ECE = $\sum_b (n_b/n)|\overline p_b-\overline y_b|$; пустые интервалы не вносят вклада. Brier = $n^{-1}\sum_i(p_i-y_i)^2$.
# ΔAUC = p_raw − Logistic (плюс выгоден ядру); Δlog loss = калиброванный − Raw KRR (минус выгоден калибровке). Если интервал содержит ноль, данные совместимы с отсутствием различия. Оцениваем также величину эффекта.
# %%
def stratified_indices(labels,rng):
    groups=[np.flatnonzero(labels==c) for c in (0,1)]
    return np.concatenate([rng.choice(group,len(group),replace=True) for group in groups])
check_rng=np.random.default_rng(2026)
probe=stratified_indices(ytest,check_rng)
assert np.array_equal(np.bincount(ytest[probe],minlength=2),np.bincount(ytest,minlength=2))
assert len(probe)==len(ytest) and len(np.unique(probe))<len(probe)
# Одинаковая модель при общих индексах обязана иметь нулевую парную разность.
assert roc_auc_score(ytest[probe],predictions['Logistic'][probe])-roc_auc_score(ytest[probe],predictions['Logistic'][probe])==0
rng=np.random.default_rng(SEED+100)
boot_auc={name:[] for name in predictions};boot_loss={name:[] for name in predictions}
for _ in range(BOOT_REPEATS):
    ix=stratified_indices(ytest,rng)
    for name,p in predictions.items():
        boot_auc[name].append(roc_auc_score(ytest[ix],rank_scores[name][ix]));boot_loss[name].append(log_loss(ytest[ix],np.clip(p[ix],EPS,1-EPS),labels=[0,1]))
boot_auc=pd.DataFrame(boot_auc);boot_loss=pd.DataFrame(boot_loss)
def ci(v):return np.quantile(v,[.025,.975])
rows=[]
for metric,frame in [('ROC-AUC',boot_auc),('log_loss',boot_loss)]:
    for name in predictions:
        lo,hi=ci(frame[name]);rows.append({'metric':metric,'model':name,'point':metric_table.loc[name,metric],'low95':lo,'high95':hi})
intervals=pd.DataFrame(rows);display(intervals)
differences=pd.DataFrame({'AUC: Raw−Logistic':boot_auc['Raw KRR']-boot_auc.Logistic,'LL: Platt−Raw':boot_loss.Platt-boot_loss['Raw KRR'],'LL: Isotonic−Raw':boot_loss.Isotonic-boot_loss['Raw KRR']})
points=[metric_table.loc['Raw KRR','ROC-AUC']-metric_table.loc['Logistic','ROC-AUC'],metric_table.loc['Platt','log_loss']-metric_table.loc['Raw KRR','log_loss'],metric_table.loc['Isotonic','log_loss']-metric_table.loc['Raw KRR','log_loss']]
diff_summary=pd.DataFrame([{'comparison':name,'point':point,'low95':ci(differences[name])[0],'high95':ci(differences[name])[1]} for name,point in zip(differences,points)]);display(diff_summary)
fig,axes=plt.subplots(1,3,figsize=(13,3.5))
for ax,(name,v) in zip(axes,differences.items()):ax.hist(v,bins=40);ax.axvline(0,color='red',linestyle='--');ax.set_title(name)
plt.tight_layout();plt.show()
assert len(boot_auc)==BOOT_REPEATS and np.isfinite(boot_auc).all().all()
assert all(reliability(ytest,p).n.sum()==len(ytest) for p in predictions.values())
assert np.isclose(metrics(np.array([0,1]),np.array([.2,.8]),np.array([.2,.8]))['ECE'],.2)
assert platt_a>=0 and np.all(np.diff(isotonic.predict(np.sort(cal_score)))>=-1e-12)
print('Проверки разбиения, PSD ядра, невязки, ECE, монотонности и bootstrap: OK')
# %% [markdown]
# Неопределённость интервалов не является вероятностью истинности гипотезы; при 2000 повторах сами границы имеют Monte Carlo-погрешность. Интервалы для нескольких сравнений представлены отдельно, без поправки на множественность.
# ## 3.12 Итоговые выводы по фактическому запуску
# Следующая ячейка программно собирает выводы. Bootstrap условен на моделях и фиксированных долях классов; он не учитывает смену train и выбор параметров. После просмотра test настройки не меняем.
# %%
lines=[f'У fLength асимметрия {Xtr.fLength.skew():.2f}; доля вне IQR-границ {out.fLength:.1%}. Выбрана обработка {chosen_scaler}. Масштабирование меняет расстояния и ядро, но не устраняет хвост.',
'Эффективные ранги трёх режимов: '+', '.join(f'{v:.1f}' for v in geometry.effective_rank)+'. Рост локальности уменьшает сходство разных объектов.',
f'Kernel PCA иллюстрирует геометрию и не задаёт выбор. CV: множитель gamma {best_factor:g}, lambda {best_lambda:g}, AUC {winner.auc_mean:.4f}; train AUC {roc_auc_score(ytr,train_score):.4f}. Регуляризация подавляет малые спектральные направления, но лучшая обусловленность не гарантирует лучшего AUC.',
f'Score вне [0,1]: train {model_diagnostics.train_outside01:.1%}, calibration {model_diagnostics.cal_outside01:.1%}. Даже score внутри диапазона не гарантирует калибровку.',
f'На calibration {len(ycal)} объектов. Platt оценивает два параметра, isotonic гибче и создаёт связи. Итоговые вероятностные потери и AUC приведены выше.']
for r in diff_summary.itertuples():
    status='интервал включает ноль' if r.low95<=0<=r.high95 else 'интервал не включает ноль'
    lines.append(f'{r.comparison}: изменение {r.point:.4f}, 95% CI [{r.low95:.4f}, {r.high95:.4f}]; {status}.')
lines.append('По log loss изменение после Platt и isotonic нужно оценивать по интервалам разностей, а не только по точечному выигрышу. ECE может ухудшиться одновременно со снижением log loss: это разные характеристики. На reliability diagram редкие интервалы особенно нестабильны.')
lines.append('В трёх геометрических режимах численный ранг может оставаться полным при заметно различающемся эффективном ранге: первый зависит от малого допуска, второй — от распределения спектральной массы. На kernel PCA могут быть видны смешение классов и локальные группы; двумерная картинка не доказывает превосходства параметра.')
lines.append('Сравниваем эффект с его неопределённостью, отдельно для ранжирования и вероятностных потерь. Выводы ограничены фиксированными моделями, разбиением и симуляционными данными; практическая польза в реальном потоке частиц здесь не установлена.')

# Конкретные ответы на вопросы 4, 7–8, 11 задания.
lines.append(f'На kernel PCA для gamma0 заметны группы объектов, но классы смешиваются во всех трёх проекциях. CV выбрала множитель {best_factor:g}: это независимый от изображения результат. Формального визуального победителя не задавали, поэтому утверждать совпадение двух критериев нельзя.')
for name in ['Platt','Isotonic']:
    delta=metric_table.loc[name]-metric_table.loc['Raw KRR']
    lines.append(f'{name} относительно p_raw: ΔAUC={delta["ROC-AUC"]:+.4f}, ΔPR-AUC={delta["PR-AUC (AP)"]:+.4f}, Δlog loss={delta["log_loss"]:+.4f}, ΔBrier={delta["Brier"]:+.4f}, Δaccuracy={delta["accuracy"]:+.4f}, ΔECE={delta["ECE"]:+.4f}.')
lines.append(f'Isotonic выдала {len(np.unique(predictions["Isotonic"]))} различных вероятностей на test; Platt — {len(np.unique(predictions["Platt"]))}. При {len(ycal)} calibration-объектах ступени isotonic могут опираться на небольшие группы. Это объяснение риска, а не доказанная зависимость от объёма: отдельный эксперимент с разными размерами calibration не проводился.')
r=diff_summary.iloc[0]
lines.append(f'Нелинейная модель изменила test AUC на {r.point:+.4f} (примерно {100*r.point:+.2f} процентного пункта), CI [{r.low95:.4f}, {r.high95:.4f}]. '+('Интервал выше нуля поддерживает улучшение ранжирования при данном условном bootstrap. ' if r.low95>0 else 'Убедительного положительного отличия по этому интервалу не получено. ')+'Практическую значимость для телескопа установить нельзя без требований к допустимому фону, порогу и реальному распределению; статистический результат не равен эксплуатационной пользе.')

display(Markdown('\n\n'.join(lines)))
artifacts=Path('results');artifacts.mkdir(exist_ok=True)
for name,frame in [('test_metrics',metric_table),('bootstrap_intervals',intervals),('bootstrap_differences',diff_summary),('kernel_cv',search_summary),('kernel_geometry',geometry),('baseline_cv',baseline_summary)]:frame.to_csv(artifacts/f'{name}.csv')
pd.DataFrame({'source_row':subset[test_idx],'y':ytest,'kernel_score':test_score,**predictions}).to_csv(artifacts/'test_predictions.csv',index=False)
np.savez(artifacts/'split_indices.npz',subset=subset,train=train_idx,calibration=cal_idx,test=test_idx)
cal_predictions={'Logistic':baseline_cal,'Raw KRR':np.clip(cal_score,EPS,1-EPS),'Platt':expit(platt_a*cal_score+platt_b),'Isotonic':isotonic.predict(cal_score)}
pd.DataFrame({'source_row':subset[cal_idx],'y':ycal,'kernel_score':cal_score,**cal_predictions}).to_csv(artifacts/'calibration_predictions.csv',index=False)
boot_auc.to_csv(artifacts/'bootstrap_auc_samples.csv',index=False);boot_loss.to_csv(artifacts/'bootstrap_loss_samples.csv',index=False)
differences.to_csv(artifacts/'bootstrap_difference_samples.csv',index=False)
search.to_csv(artifacts/'kernel_cv_folds.csv',index=False);baseline_cv.to_csv(artifacts/'baseline_cv_folds.csv',index=False)
np.savez(artifacts/'kernel_eigenvalues.npz',**geometry_eigenvalues)
model_diagnostics.to_csv(artifacts/'kernel_model_diagnostics.csv')
print('Результаты текущего запуска сохранены в results/.')
# %% [markdown]
# ## Вклад и статус
# Закреплённые блоки: Павел — данные, исходная модель, калибровка, метрики; Ирина — геометрия, kernel PCA и bootstrap; Алексей — гипотезы, подбор kernel ridge и общая сборка. Связующий раздел 3.6 подготовлен для интеграции, личное выполнение участником не подтверждается этим notebook. Описание фактического вклада команда уточняет перед сдачей.
# Материалы подготовлены с помощью ИИ; участникам нужно проверить расчёты и уметь объяснить результаты.
# ## Источники
# - [UCI MAGIC: данные и признаки](https://archive.ics.uci.edu/dataset/159/magic+gamma+telescope).
# - [scikit-learn: preprocessing](https://scikit-learn.org/stable/modules/preprocessing.html), [предотвращение утечки](https://scikit-learn.org/stable/common_pitfalls.html#data-leakage).
# - [RBF-ядро](https://scikit-learn.org/stable/modules/metrics.html#rbf-kernel), [kernel ridge](https://scikit-learn.org/stable/modules/kernel_ridge.html).
# - [Schölkopf, Smola, Müller: Kernel PCA](https://doi.org/10.1162/089976698300017467).
# - [Вероятностная калибровка](https://scikit-learn.org/stable/modules/calibration.html).
# - [SciPy: bootstrap](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.bootstrap.html). Здесь стратификацию и общие индексы реализуем явно, без готовой общей функции.

# %% [markdown]
# ## Проверка покрытия требований Павла и Ирины
# - § 3.2–3.3: источник и смысл 10 признаков, два класса, 1200 объектов, допустимая доля меньшего класса, отсутствие пропусков, фиксированные стратифицированные split и CV; преобразования обучаются только на train/fold.
# - § 3.4.1: распределения всех признаков; диагностика fLength; два обоснованных масштаба; графики до и после на train.
# - § 3.4.2: одинаковые CV-fold логистической модели; средние и выборочные std AUC/log loss; выбор обработки с объяснением; переобучение на train; calibration/test-предсказания текущего запуска сохранены.
# - § 3.5.1–3.5.2: медиана ненулевых квадратов расстояний; три gamma; подматрицы и распределения сходств; полный спектр, допуск и численный/эффективный ранги; объяснение локальности.
# - § 3.5.3: три двумерные kernel PCA, центрирование и легенды классов; визуализация не участвует в подборе.
# - § 3.7: Platt/isotonic только на calibration; p_raw; шесть метрик четырёх вариантов; единая reliability diagram с наполнением интервалов; объяснение ранжирования, вероятностных потерь и связей.
# - § 3.8: 2000 парных стратифицированных повторов без переобучения; распределения и 95%-интервалы метрик и требуемых разностей; графики с нулём; величина эффекта и границы интерпретации.
# - § 3.10–3.12: программный сбор результатов, источники, интерпретации и статус вклада. Раздел 3.6 обеспечивает зависимость блоков; вклад Алексея нужно согласовать отдельно. Google Colab как удалённый сервис не проверялся; полный последовательный запуск проверяется локально.
