"""Графики по опубликованным таблицам. Запуск из корня проекта."""
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

INK, GRAY = '#172d46', '#526578'
TEAL, SKY, RUST = '#007b71', '#b0dad5', '#bd5425'

def frame(title, subtitle, height=4.2):
    fig = plt.figure(figsize=(10.8, height),facecolor='white')
    fig.text(.04,1-.42/height,title,fontsize=16,weight='bold',color=INK)
    fig.text(.04,1-.73/height,subtitle,fontsize=10.6,color=GRAY)
    return fig

def clean(ax):
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0,pad=8,colors=GRAY,labelsize=10)

def generalization():
    df = pd.read_csv('reports/robustness/logo.csv')
    a = df[df.method=='blend'].sort_values('tpr_at_fpr_1pct',ascending=False)
    names = {'Llama-3.1-70B-Instruct':'Llama 3.1 · 70B','Llama-2-7b-chat-hf':'Llama 2 · 7B',
             'Qwen2-72B-Instruct':'Qwen 2 · 72B','DeepSeek-V4-Flash-0731':'DeepSeek V4 Flash',
             'Mistral-7B-Instruct-v0.3':'Mistral · 7B','Qwen3.5-122B-A10B-FP8-fix':'Qwen 3.5 · 122B'}
    fig = frame('Сколько генераций находит детектор на новой модели',
                'Каждую модель по очереди исключал из обучения. Доля ложных срабатываний не выше 1%.',4.4)
    ax = fig.add_axes([.04,.1,.93,.67])
    ax.set(xlim=(-.34,1.26),ylim=(-.5,5.5))
    ax.axis('off')
    for y,r in enumerate(a.itertuples()):
        x = r.tpr_at_fpr_1pct
        j = 5-y
        ax.text(-.34,j,names[r.generator],va='center',color=INK,fontsize=11.2)
        ax.barh(j,1,height=.36,color='#eaf0f3')
        ax.barh(j,x,height=.36,color=TEAL)
        ax.text(x+.016,j,('{:.1%}'.format(x)).replace('.',','),color=INK,weight='bold',va='center',fontsize=10.5)
        ax.text(1.235,j,'n = '+str(r.n_llm),ha='right',va='center',color=GRAY,fontsize=10)
    fig.text(.04,.04,'n — число генераций в тесте. Для всех шести проверок использовал одни и те же 610 человеческих страниц.',fontsize=9.4,color=GRAY)
    return fig

def years():
    a = pd.read_csv('reports/prevalence/cc_share.csv').query("domain == 'ALL'")
    fig = frame('Оценка доли генераций в FineWeb по году обхода',
                'Точки показывают долю после поправки на ошибки. Вертикальные линии — 95%-е интервалы.',4.95)
    for i,(lang,name) in enumerate([('en','Английский'),('ru','Русский')]):
        x = a[a.lang==lang]
        ax = fig.add_axes([.076+i*.487,.255,.405,.459])
        clean(ax)
        ax.set_title(name,loc='left',color=INK,pad=12,weight='bold',fontsize=12)
        ax.set(xlim=(2017.5,2024.5),ylim=(-.025,.665))
        ax.set_xticks(range(2018,2025))
        ax.set_yticks([0,.2,.4,.6],['0%','20%','40%','60%'])
        ax.tick_params(axis='x',labelsize=9.5)
        ax.grid(axis='y',color='#dfe6ea',linewidth=.8)
        ax.vlines(x.year,x.ci_low,x.ci_high,lw=3,color=SKY)
        ax.scatter(x.year,x.raw_share,marker='D',s=32,color=RUST,zorder=3)
        ax.scatter(x.year,x.corrected_share,s=65,color=TEAL,zorder=4,edgecolor='white',linewidth=1)
        for yr in set(range(2018,2025))-set(x.year):
            ax.text(yr,.02,'–',ha='center',color=GRAY)
    handles = [Line2D([],[],marker=m,linestyle='',color=c,markersize=7) for c,m in [(TEAL,'o'),(RUST,'D')]]
    fig.legend(handles,['После поправки','Доля срабатываний'],loc='lower left',bbox_to_anchor=(.026,.061),frameon=False,ncol=2,labelcolor=INK)
    fig.text(.04,.031,'В расчёте 6 700 страниц. Прочерк означает, что в выборке нет страниц за этот год.',fontsize=9.4,color=GRAY)
    return fig

def methods():
    a = pd.read_csv('reports/training/metrics.csv').sort_values('pr_auc',ascending=False)
    names={'blend':'Бустинг + TF-IDF','blend_e5':'Смесь с E5','style':'Бустинг','tfidf':'TF-IDF','e5':'E5','judge':'Qwen · судья'}
    fig = frame('Сравнение на отложенных страницах',
                '4 113 страниц  /  993 генерации  /  5 разбиений по группам',3.95)
    ax = fig.add_axes([.04,.053,.93,.724])
    ax.set(xlim=(-.36,1.49),ylim=(-.6,6.35))
    ax.axis('off')
    for x,label,align in [(-.36,'Метод','left'),(0,'PR-AUC','left'),(1.19,'ROC-AUC','right'),(1.45,'F1','right')]:
        ax.text(x,5.95,label,color=GRAY,fontsize=10,ha=align,va='center')
    for y,r in enumerate(a.itertuples()):
        j = 5-y
        bold = 'bold' if not y else 'normal'
        ax.text(-.36,j,names[r.method],va='center',color=INK,fontsize=11,weight=bold)
        ax.barh(j,r.pr_auc,height=.35,color=TEAL if not y else '#96b5c4')
        for x,v,align in [(r.pr_auc+.019,r.pr_auc,'left'),(1.19,r.roc_auc,'right'),(1.45,r.f1,'right')]:
            ax.text(x,j,f'{v:.3f}'.replace('.',','),color=INK,va='center',fontsize=10.6,weight=bold,ha=align)
    return fig

if __name__=='__main__':
    dest = Path('reports/figures')
    dest.mkdir(exist_ok=True,parents=True)
    for fn in (methods,generalization,years):
        fig = fn()
        fig.savefig(dest/(fn.__name__+'.png'),dpi=160,facecolor='white')
        plt.close(fig)
