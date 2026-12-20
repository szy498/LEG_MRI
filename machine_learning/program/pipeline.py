"""Execute a versioned JIIM batch from its own tables, scripts and saved partitions."""
from pathlib import Path
from datetime import datetime
from contextlib import contextmanager
import argparse,json,os,subprocess,sys

def now():return datetime.now().astimezone().isoformat(timespec='seconds')
def read(path):return json.loads(Path(path).read_text('utf-8-sig'))
def save(path,obj):
    tmp=path.with_suffix('.writing');tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2),'utf-8');tmp.replace(path)

@contextmanager
def lock(root):
    f=(root/'.run.lock').open('a+b')
    try:
        f.seek(0,2)
        if not f.tell():f.write(b'0');f.flush()
        f.seek(0)
        if os.name=='nt':
            import msvcrt
            msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
        else:
            import fcntl
            fcntl.flock(f.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
    except OSError:
        f.close();raise RuntimeError('此批实验正在运行。')
    try:yield
    finally:f.close()

STAGES=[
 ('读取五张工作表并建立受试者划分','inputs.py',False),
 ('训练内相关性、稳定性、LASSO 与袋外排序','selection.py',True),
 ('确定各内外层训练分区的定量基准','screening.py',True),
 ('固定定量特征与组学三类提名建模','revision_fit.py',True),
 ('自主 XGBoost、HbA1c 与轻量消融','augment_fit.py',True),
 ('仅用内层结果选择简约及整体 RF','recommend.py',True),
 ('原稿高影响个体的训练分区','influence_prepare.py',True),
 ('三种核心 RF 删除后重新拟合','influence_fit.py',True),
 ('外层留出受试者的 SHAP 与置换重要性','interpretation.py',True),
 ('各分区筛选记录','selection_tables.py',False),
 ('逐人配对推断与完整性能','revision_statistics.py',False),
 ('组学提名、定量一致性和特征稳定性','revision_stability.py',False),
 ('HbA1c 实测值、球形度、消融及重拟合汇总','extension_statistics.py',False),
 ('复核实际模型与折外预测','revision_verify.py',False),
 ('科研图件','revision_figures.py',False),('八册结果工作簿','revision_workbooks.py',False),
 ('中文 Word 结果汇总','revision_report.py',False),('英文结果和审稿回复','revision_manuscript.py',False)]

def execute(root,mode='resume',workers=None):
    root=Path(root).resolve();cfg=read(root/'run.json');workers=cfg['workers'] if workers is None else workers
    if not 1<=workers<=61:raise ValueError('并行外层折数应为 1–61。')
    for folder in ('01_protocol', '06_statistics'):
        (root / folder).mkdir(exist_ok=True)
    with lock(root):
        (root/'.pause_requested').unlink(missing_ok=True)
        marker=root/'completed_stages.json';done=read(marker) if marker.exists() else {}
        if mode=='export' and 'interpretation.py' not in done:
            raise ValueError('模型及外层解释完成后可以重新导出。')
        with (root/'运行日志.txt').open('a',encoding='utf-8',buffering=1) as log:
            def emit(msg):
                log.write(msg+'\n')
                if sys.stdout:print(msg,flush=True)
            def status(value,stage,message=''):
                save(root/'status.json',dict(state=value,stage=stage,detail=message,time=now(),pid=os.getpid()))
            title='准备运行'
            try:
                emit(f"{now()}  {cfg['protocol_version']}  {root.name}  {mode}")
                start=next(i for i,s in enumerate(STAGES) if s[1]=='selection_tables.py') if mode=='export' else 0
                for title,script,parallel in STAGES[start:]:
                    if mode=='resume' and script in done:continue
                    if (root/'.pause_requested').exists():status('已暂停',title);return 0
                    status('运行中',title);emit(now()+'  '+title)
                    cmd=[sys.executable,'-B','-u',str(root/'program'/script),str(root)]
                    if parallel:cmd.append(str(workers))
                    env=dict(os.environ,PYTHONIOENCODING='utf-8',PYTHONDONTWRITEBYTECODE='1')
                    with subprocess.Popen(cmd,cwd=root,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                                          text=True,encoding='utf-8',errors='replace') as proc:
                        for line in proc.stdout:emit(line.rstrip())
                        rc=proc.wait()
                    if rc==75:status('已暂停',title);return 0
                    if rc:raise RuntimeError(title+' 退出码 '+str(rc))
                    done[script]=now();save(marker,done)
                status('已完成','Word、图件与工作簿');emit('结果目录 '+str(root/'08_delivery'));return 0
            except Exception as err:
                status('需要处理',title,str(err));raise

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('operation',choices=['_run','resume','export']);p.add_argument('path')
    p.add_argument('--mode',choices=['resume','export'],default='resume');p.add_argument('--workers',type=int)
    args=p.parse_args();sys.exit(execute(args.path,args.mode if args.operation=='_run' else args.operation,args.workers))
