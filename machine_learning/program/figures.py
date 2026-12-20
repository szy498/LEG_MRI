from protocol import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import colors
from matplotlib.lines import Line2D
from matplotlib.cm import ScalarMappable
from scipy.stats import rankdata
from textwrap import fill
plt.rcParams.update({'font.family':'Times New Roman','font.size':13,'axes.titlesize':15,'axes.labelsize':14,
 'legend.fontsize':10.8,'axes.spines.right':False,'axes.spines.top':False,'pdf.fonttype':42,'svg.fonttype':'none'})
COL=['#526F83','#045796','#29988E','#7DA888','#88689A','#BA794D']
ST=['--','-','-.',':',(0,(6,2,1,2)),(0,(2,1))]
MARK=['s','o','D','^','v','p']
FEATURE={'IMAT_to_Muscle_Ratio_pct':'IMAT-to-muscle','IMAT_pct_Tissue':'IMAT-to-tissue',
 'SMFF_median':'SMFF median','SMFF_25perc':'SMFF P25','SMFF_std':'SMFF SD','Subcutaneous_pct_Tissue':'Subfat-to-tissue',
 'Muscle_pct_Tissue':'Muscle-to-tissue','SMFF_mean':'SMFF mean','HbA1c':'HbA1c'}
def short(f):return FEATURE.get(f,f.replace('Subcutaneous_Fat','Subfat').replace('_original_',' ').replace('firstorder_','FO ').replace('glcm_','GLCM ').replace('shape_','shape ').replace('_',' '))
def export(fig,out,key):
    for ext in ('png','pdf','svg'):fig.savefig(out/(key+'.'+ext),dpi=300,bbox_inches='tight',pad_inches=.13,facecolor='white')
    plt.close(fig)
