import cv2
import torch
import numpy as np
from facenet_pytorch import MTCNN, InceptionResnetV1
from PIL import Image
import os

# Configuration
THRESHOLD = 0.7  # Threshold for comparison
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

class FaceRecognitionSystem:
    def __init__(self):
        print(f"dang chay tren thiet bi: {DEVICE}")
        
        # 1. using mtcnn for face detection
        # keep_all=False: detect only 1 face
        self.mtcnn = MTCNN(
            image_size=160, margin=0, min_face_size=20,
            thresholds=[0.6, 0.7, 0.7], factor=0.709, post_process=True,
            device=DEVICE
        )

        # 2. using facenet (inceptionresnetv1) -> feature extraction
        # Pretrained 'vggface2' is the best dataset for face recognition
        self.resnet = InceptionResnetV1(pretrained='vggface2').eval().to(DEVICE)
        
        self.known_embedding = None

    def load_reference_image(self, image_path):
        """Preparation step: load reference image and create feature vector"""
        if not os.path.exists(image_path):
            print(f"error : can't find file image ~{image_path}")
            return False
            
        try:
            img = Image.open(image_path)
            # using mtcnn to crop and normalize face from reference image
            img_cropped = self.mtcnn(img)

            if img_cropped is not None:
                # create embedding for reference image
                img_embedding = self.resnet(img_cropped.unsqueeze(0).to(DEVICE))
                self.known_embedding = img_embedding.detach() # save for comparison
                print("da load anh thanh cong!")
                return True
            else:
                print("Khong tim thay khuon mat trong anh mau.")
                return False
        except Exception as e:
            print(f"Loi xu ly anh mau: {e}")
            return False

    def process_webcam(self):
        """Execution step: process webcam in real-time"""
        # 3. access webcam using opencv
        cap = cv2.VideoCapture(0)
        
        print("dang khoi dong camera, click q to exits")

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            # Convert color (OpenCV) -> RGB (PIL)
            img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(img_rgb)

            # Detect face using MTCNN
            boxes, _ = self.mtcnn.detect(pil_img)

            if boxes is not None:
                for box in boxes:
                    # Bounding box coordinates
                    x1, y1, x2, y2 = [int(b) for b in box]
                    
                    # crop face area to input into facenet
                    # handle edges -> avoid errors when face is near image border
                    try:
                        face_img = pil_img.crop((x1, y1, x2, y2))
                        # Resize to 160x160 (FaceNet input size)
                        face_img = face_img.resize((160, 160))
                        
                        # prepare tensor
                        face_tensor = torch.tensor(np.array(face_img)).permute(2, 0, 1).float()
                        face_tensor = (face_tensor - 127.5) / 128.0 # normalize
                        face_tensor = face_tensor.unsqueeze(0).to(DEVICE)

                        # Extract features of current face
                        current_embedding = self.resnet(face_tensor).detach()

                        # matching time !
                        # calculate Cosine Similarity
                        cos = torch.nn.CosineSimilarity(dim=1, eps=1e-6)
                        similarity = cos(current_embedding, self.known_embedding).item()

                        # check condition
                        if similarity > THRESHOLD:
                            label = f"Matched ({similarity:.2f})"
                            color = (0, 255, 0) # green
                        else:
                            label = f"Unknown ({similarity:.2f})"
                            color = (0, 0, 255) # red

                        # draw box - label on frame
                        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                        cv2.putText(frame, label, (x1, y1 - 10), 
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
                                    
                    except Exception as e:
                        continue

            # show 
            cv2.imshow('FaceNet Real-time Recognition', frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    app = FaceRecognitionSystem()
    
    # path to reference image
    sample_path = "data/sample.jpg"
    
    if app.load_reference_image(sample_path):
        app.process_webcam()