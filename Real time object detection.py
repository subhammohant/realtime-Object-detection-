import cv2 
import numpy as np                          

cap = cv2.VideoCapture(0)

net = cv2.dnn.readNetFromCaffe("deploy.prototxt","mobilenet_iter_73000.caffemodel")

# label classes 

classes = ['background','aeroplane','face','bicycle','bottle','bird','boat','car','bus','chair','cow','dog','cat','person','sheep','sofa','train']

while True:      
    ret,frame = cap.read()
    h,w = frame.shape[:2]
    blob= cv2.dnn.blobFromImage(frame,0.007843,(300,300),127.5)
    net.setInput(blob)
    
    detection = net.forward()
    
    for i in range(detection.shape[2]):
        confidence = detection[0,0,i,2]
        
        if confidence>0.5:
            idx = int(detection[0,0,i,1])
            box = detection[0,0,i,3:7]* np.array([w,h,w,h])
            x1,y1,x2,y2 = box.astype(int) 
            
            text = f'classes{[idx]}:{confidence:.2f}' 
            
            cv2.putText(frame,text,(x1,y1-10),cv2.FONT_HERSHEY_SIMPLEX,0.6,(0,255,0),2)
            
            cv2.rectangle(frame,(x1,y1),(x2,y2), (0,225,0),2)
            
            
    cv2.imshow("Real time detection",frame)
    
    if cv2.waitKey(1)& 0XFF == 27:
        break
    

cap.release()

cv2.destroyAllWindows()
    
        
