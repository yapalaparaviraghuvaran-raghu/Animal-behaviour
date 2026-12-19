import csv, copy, json, random, time
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Run from the project root: python train_convnext_90_attempt.py
SEED=42
ROOT=Path("processed_dataset")
BASE=Path("outputs/convnext_tiny/best_model.pth")
OUT=Path("outputs/convnext_90_attempt")
OUT.mkdir(parents=True, exist_ok=True)
SIZE=288
BATCH=8
EPOCHS=30
PATIENCE=7
DEVICE=torch.device("cuda" if torch.cuda.is_available() else "cpu")
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.benchmark=True

class CSVDataset(Dataset):
    def __init__(self, split, transform, mapping=None):
        self.folder=ROOT/split
        with (self.folder/"labels.csv").open(encoding="utf-8-sig",newline="") as f:
            rows=list(csv.DictReader(f))
        labels=sorted({r["label"].strip() for r in rows})
        # Preserve the original model's output-neuron order from its reported evaluation.
        original_order=["Eating","Walking","Resting","Aggressive","Attacking"]
        ordered=[c for c in original_order if c in labels]
        ordered += [c for c in labels if c not in ordered]
        self.mapping=mapping or {c:i for i,c in enumerate(ordered)}
        self.transform=transform
        self.samples=[]
        for r in rows:
            p=self.folder/r["filename"].strip()
            lab=r["label"].strip()
            if p.is_file() and lab in self.mapping:
                self.samples.append((p,self.mapping[lab]))
    def __len__(self): return len(self.samples)
    def __getitem__(self,i):
        p,y=self.samples[i]
        with Image.open(p) as im: x=im.convert("RGB")
        return self.transform(x),y

norm=transforms.Normalize([.485,.456,.406],[.229,.224,.225])
train_tf=transforms.Compose([
    transforms.RandomResizedCrop(SIZE,scale=(.72,1.0),ratio=(.85,1.15)),
    transforms.RandomHorizontalFlip(),
    transforms.RandAugment(num_ops=2,magnitude=7),
    transforms.ToTensor(),norm])
eval_tf=transforms.Compose([
    transforms.Resize(SIZE+32),transforms.CenterCrop(SIZE),transforms.ToTensor(),norm])
tr=CSVDataset("train",train_tf)
classes=sorted(tr.mapping,key=tr.mapping.get)
va=CSVDataset("valid",eval_tf,tr.mapping)
te=CSVDataset("test",eval_tf,tr.mapping)
tl=DataLoader(tr,batch_size=BATCH,shuffle=True,num_workers=0,pin_memory=DEVICE.type=="cuda")
vl=DataLoader(va,batch_size=BATCH,shuffle=False,num_workers=0,pin_memory=DEVICE.type=="cuda")
xl=DataLoader(te,batch_size=BATCH,shuffle=False,num_workers=0,pin_memory=DEVICE.type=="cuda")
print("Device:",DEVICE, "| GPU:",torch.cuda.get_device_name(0) if DEVICE.type=="cuda" else "CPU")
print("Classes:",classes,"| images:",len(tr),len(va),len(te))
model=models.convnext_tiny(weights=None)
model.classifier[2]=nn.Linear(model.classifier[2].in_features,len(classes))
if BASE.is_file():
    obj=torch.load(BASE,map_location="cpu",weights_only=False)
    if isinstance(obj,dict):
        for k in ("state_dict","model_state_dict","model"):
            if k in obj and isinstance(obj[k],dict): obj=obj[k]; break
    obj={k.removeprefix("module."):v for k,v in obj.items()}
    missing,unexpected=model.load_state_dict(obj,strict=False)
    if any(k.startswith("features.") for k in missing):
        raise RuntimeError("Existing checkpoint backbone did not load; stopping safely.")
    print("Initialized from existing best checkpoint:",BASE)
else:
    raise FileNotFoundError(f"Expected existing checkpoint {BASE}; stopping to protect the baseline.")
model.to(DEVICE)
loss_fn=nn.CrossEntropyLoss(label_smoothing=.03)
opt=torch.optim.AdamW([
    {"params":model.features.parameters(),"lr":8e-6},
    {"params":model.classifier.parameters(),"lr":4e-5}],weight_decay=.02)
sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=EPOCHS)
scaler=torch.amp.GradScaler("cuda",enabled=DEVICE.type=="cuda")

def evaluate(loader):
    model.eval(); loss_sum=0.; ys=[]; ps=[]
    with torch.no_grad():
        for x,y in loader:
            x=x.to(DEVICE); y=y.to(DEVICE)
            with torch.autocast(device_type=DEVICE.type,dtype=torch.float16,enabled=DEVICE.type=="cuda"):
                z=model(x); loss=loss_fn(z,y)
            loss_sum+=loss.item()*len(y); ys.extend(y.cpu().tolist()); ps.extend(z.argmax(1).cpu().tolist())
    return loss_sum/max(1,len(ys)),accuracy_score(ys,ps),ys,ps

history=[]; best_val=-1.; best_loss=float("inf"); best_epoch=0; best_state=None; stale=0
(OUT/"history.jsonl").write_text("",encoding="utf-8")
start=time.time()
for epoch in range(1,EPOCHS+1):
    model.train(); total=0.; ys=[]; ps=[]
    for x,y in tl:
        x=x.to(DEVICE); y=y.to(DEVICE); opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type=DEVICE.type,dtype=torch.float16,enabled=DEVICE.type=="cuda"):
            z=model(x); loss=loss_fn(z,y)
        scaler.scale(loss).backward(); scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        scaler.step(opt); scaler.update()
        total+=loss.item()*len(y); ys.extend(y.detach().cpu().tolist()); ps.extend(z.detach().argmax(1).cpu().tolist())
    sched.step()
    train_loss=total/len(tr); train_acc=accuracy_score(ys,ps)
    val_loss,val_acc,_,_=evaluate(vl)
    rec={"epoch":epoch,"train_loss":train_loss,"train_accuracy":train_acc,"val_loss":val_loss,"val_accuracy":val_acc}
    history.append(rec)
    with (OUT/"history.jsonl").open("a",encoding="utf-8") as f: f.write(json.dumps(rec)+"\n")
    print(f"Epoch {epoch:02d}/{EPOCHS} | train loss {train_loss:.4f} acc {train_acc*100:.2f}% | val loss {val_loss:.4f} acc {val_acc*100:.2f}%",flush=True)
    if val_acc>best_val or (val_acc==best_val and val_loss<best_loss):
        best_val=val_acc; best_loss=val_loss; best_epoch=epoch; stale=0
        best_state=copy.deepcopy({k:v.detach().cpu() for k,v in model.state_dict().items()})
        torch.save(best_state,OUT/"best_model.pth")
        print("  Saved new best validation checkpoint.",flush=True)
    else:
        stale+=1
        if stale>=PATIENCE:
            print("Early stopping: validation has not improved.",flush=True); break

if best_state is None: raise RuntimeError("No checkpoint produced.")
model.load_state_dict(best_state)
test_loss,test_acc,ys,ps=evaluate(xl)
cm=confusion_matrix(ys,ps,labels=list(range(len(classes))))
report=classification_report(ys,ps,labels=list(range(len(classes))),target_names=classes,output_dict=True,zero_division=0)
summary={"best_epoch":best_epoch,"best_validation_accuracy":best_val,"test_accuracy":test_acc,"test_correct":int(sum(a==b for a,b in zip(ys,ps))),"test_total":len(ys),"classes":classes,"classification_report":report,"confusion_matrix":cm.tolist(),"note":"Selected checkpoint by validation accuracy; test evaluated at the end."}
(OUT/"summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
print("\nFINAL RESULT")
print(f"Best validation: {best_val*100:.2f}% (epoch {best_epoch})")
print(f"Test accuracy: {test_acc*100:.2f}% ({summary['test_correct']}/{summary['test_total']})")
print(classification_report(ys,ps,labels=list(range(len(classes))),target_names=classes,zero_division=0))
print("Confusion matrix (rows=true, columns=predicted):\n",cm)
print("Saved new model/results to:",OUT.resolve())
print(f"Elapsed minutes: {(time.time()-start)/60:.1f}")
