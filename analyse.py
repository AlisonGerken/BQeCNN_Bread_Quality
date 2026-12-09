import argparse,json
from pathlib import Path
import cv2,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def analyse(image,outdir,min_area=12,mm_per_pixel=None):
 out=Path(outdir);out.mkdir(parents=True,exist_ok=True)
 img=cv2.imread(str(image));
 if img is None:raise ValueError(f'Cannot read image: {image}')
 gray=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
 # Estimate bread region; user should review mask, especially on light backgrounds.
 bg=cv2.GaussianBlur(img,(5,5),0)
 hsv=cv2.cvtColor(bg,cv2.COLOR_BGR2HSV)
 if np.mean(gray[:20,:20])<70:mask=(gray>25).astype('uint8')*255
 else:
  mask=np.uint8((hsv[:,:,1]>22)&(gray<245))*255
 kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(7,7));mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,kernel)
 count,labels,stats,_=cv2.connectedComponentsWithStats(mask)
 if count>1:
  i=1+np.argmax(stats[1:,cv2.CC_STAT_AREA]);mask=np.uint8(labels==i)*255
 else:raise ValueError('Bread region not found; try an image with contrasting background')
 # Erode boundary to reduce crust contribution; morphology is illustrative, not calibrated.
 roi=cv2.erode(mask,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(11,11)))
 med=cv2.medianBlur(gray,5)
 threshold=cv2.adaptiveThreshold(med,255,cv2.ADAPTIVE_THRESH_GAUSSIAN_C,cv2.THRESH_BINARY_INV,31,5)
 threshold=cv2.bitwise_and(threshold,roi)
 threshold=cv2.morphologyEx(threshold,cv2.MORPH_OPEN,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(3,3)))
 n,lab,stats,centroids=cv2.connectedComponentsWithStats(threshold)
 pore=np.zeros_like(gray);sizes=[];overlay=img.copy();cells=[]
 for i in range(1,n):
  area=int(stats[i,cv2.CC_STAT_AREA]);x,y,w,h=stats[i,:4]
  if area<min_area or area>int(roi.sum()/255*.12):continue
  pore[lab==i]=255;sizes.append(area);cells.append({'area_px2':area,'centroid_x':float(centroids[i,0]),'centroid_y':float(centroids[i,1])})
  cv2.circle(overlay,(round(centroids[i,0]),round(centroids[i,1])),max(2,int(np.sqrt(area/np.pi))), (0,0,255),1)
 pixels=int(np.count_nonzero(roi));porosity=100*np.count_nonzero(pore)/pixels if pixels else None
 radii=np.sqrt(np.array(sizes,dtype=float)/np.pi)
 # Published PI denominator uses N * mean radius; report only when positive.
 pi=float(np.sum((radii-radii.mean())**2)/(len(radii)*radii.mean())) if len(radii)>0 and radii.mean()>0 else None
 sobel=cv2.convertScaleAbs(cv2.Sobel(med,cv2.CV_64F,1,1,ksize=3));canny=cv2.Canny(med,70,150)
 for name,arr in [('bread_mask',mask),('grayscale',gray),('median',med),('threshold',threshold),('pore_mask',pore),('sobel',sobel),('canny',canny),('pore_overlay',overlay)]:cv2.imwrite(str(out/(name+'.png')),arr)
 vals=gray[roi>0];hist=np.bincount(vals,minlength=256)
 fig,ax=plt.subplots();ax.bar(range(256),hist,width=1);ax.set(xlabel='Grayscale intensity',ylabel='Pixel count',title='Bread region histogram');fig.tight_layout();fig.savefig(out/'histogram.png',dpi=200);plt.close(fig)
 fig,ax=plt.subplots();ax.hist(sizes,bins=min(30,max(1,len(sizes))));ax.set(xlabel='Pore area (pixels squared)',ylabel='Number of pores');fig.tight_layout();fig.savefig(out/'pore_size_distribution.png',dpi=200);plt.close(fig)
 res={'image':str(image),'pore_count':len(sizes),'apparent_2d_pore_area_percent':porosity,'porosity_index_radius_variance':pi,'mean_pore_area_px2':float(np.mean(sizes)) if sizes else None,'median_pore_area_px2':float(np.median(sizes)) if sizes else None,'mean_gray':float(np.mean(vals)) if len(vals) else None,'std_gray':float(np.std(vals)) if len(vals) else None,'mean_rgb':[float(v) for v in cv2.mean(img,mask=roi)[:3][::-1]],'min_area_px2':min_area,'area_mm2_mean':float(np.mean(sizes)*mm_per_pixel**2) if sizes and mm_per_pixel else None,'notes':'Image-derived proxy. Segmentation threshold and ROI require visual checking; not interchangeable with C-Cell porosity or physical volume porosity.'}
 (out/'measurements.json').write_text(json.dumps(res,indent=2));(out/'cells.json').write_text(json.dumps(cells,indent=2));return res
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--image',required=True);p.add_argument('--outdir',default='analysis_output');p.add_argument('--min-area',type=int,default=12);p.add_argument('--mm-per-pixel',type=float);a=p.parse_args();print(json.dumps(analyse(a.image,a.outdir,a.min_area,a.mm_per_pixel),indent=2))
