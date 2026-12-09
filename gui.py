import tkinter as tk
from tkinter import filedialog,messagebox,ttk
import subprocess,sys,threading
from pathlib import Path
ROOT=Path(__file__).resolve().parent
class App:
 def __init__(self,root):
  root.title('BQe-CNN Bread Quality Research Prototype');root.geometry('830x610')
  self.data=tk.StringVar();self.image=tk.StringVar();self.color=tk.StringVar();self.crumb=tk.StringVar();self.out=tk.StringVar(value='bqe_results');self.task=tk.StringVar(value='Color');self.epochs=tk.StringVar(value='75')
  frame=ttk.Frame(root,padding=12);frame.pack(fill='both',expand=True)
  def field(label,var,folder=False):
   row=ttk.Frame(frame);row.pack(fill='x',pady=4);ttk.Label(row,text=label,width=18).pack(side='left');ttk.Entry(row,textvariable=var).pack(side='left',fill='x',expand=True)
   ttk.Button(row,text='Browse',command=lambda:var.set(filedialog.askdirectory() if folder else filedialog.askopenfilename())).pack(side='left')
  field('Class folders',self.data,True);field('Bread image',self.image);field('Colour model',self.color);field('Crumb model',self.crumb)
  row=ttk.Frame(frame);row.pack(fill='x',pady=6)
  ttk.Label(row,text='Training task').pack(side='left');ttk.Combobox(row,textvariable=self.task,values=['Color','Crumb'],width=12,state='readonly').pack(side='left',padx=8)
  ttk.Label(row,text='Epochs').pack(side='left');ttk.Entry(row,textvariable=self.epochs,width=6).pack(side='left',padx=8)
  ttk.Label(row,text='Output directory').pack(side='left');ttk.Entry(row,textvariable=self.out).pack(side='left',fill='x',expand=True)
  row=ttk.Frame(frame);row.pack(fill='x',pady=8)
  ttk.Button(row,text='Train classifier',command=self.train).pack(side='left',padx=5)
  ttk.Button(row,text='Predict + morphology',command=self.predict).pack(side='left',padx=5)
  ttk.Button(row,text='Morphology only',command=self.analyse).pack(side='left',padx=5)
  self.log=tk.Text(frame,wrap='word');self.log.pack(fill='both',expand=True)
 def run(self,args):
  self.log.insert('end','\n$ '+' '.join(args)+'\n');self.log.see('end')
  def worker():
   try:
    p=subprocess.Popen([sys.executable,*args],cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
    for line in p.stdout:self.log.after(0,lambda line=line:(self.log.insert('end',line),self.log.see('end')))
    p.wait();self.log.after(0,lambda:self.log.insert('end',f'Finished with exit code {p.returncode}\n'))
   except Exception as e:self.log.after(0,lambda e=e:messagebox.showerror('Error',str(e)))
  threading.Thread(target=worker,daemon=True).start()
 def train(self):
  if not self.data.get():return messagebox.showwarning('Missing data','Select class folder root')
  self.run(['train.py','--data',self.data.get(),'--epochs',self.epochs.get(),'--out',str(Path(self.out.get())/self.task.get().lower())])
 def predict(self):
  if not self.image.get():return messagebox.showwarning('Missing image','Select bread image')
  args=['predict.py','--image',self.image.get(),'--outdir',str(Path(self.out.get())/'prediction'),'--analyse']
  if self.color.get():args+=['--color-model',self.color.get()]
  if self.crumb.get():args+=['--crumb-model',self.crumb.get()]
  self.run(args)
 def analyse(self):
  if not self.image.get():return messagebox.showwarning('Missing image','Select bread image')
  self.run(['analyse.py','--image',self.image.get(),'--outdir',str(Path(self.out.get())/'morphology')])
if __name__=='__main__':
 root=tk.Tk();App(root);root.mainloop()
