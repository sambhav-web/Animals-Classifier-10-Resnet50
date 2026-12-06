import streamlit as st
from PIL import Image
from tensorflow.keras.models import load_model
from tensorflow.keras.applications import resnet
import numpy as np
model=load_model('model.keras')
st.title("Animal Classifier")
st.info("**Note:** This model is built using resnet as pretrained model and transfer learning with accuracy around 97%")
file=st.file_uploader("Upload Image",type=['jpg','jpeg','png'])
def classify(image):
  animals={
    0 : 'cane',
    1 : 'cavallo',
    2 : 'elefante',
    3 : 'farfalla',
    4 : 'gallina',
    5 : 'gatto',
    6 : 'mucca',
    7 : 'pecora',
    8 : 'ragno',
    9 : 'scoiattolo'
  }
  img=Image.open(image).resize((224,224))
  img=np.array(img)
  img=resnet.preprocess_input(img)
  img=img.reshape((1,224,224,3))
  pred=model.predict(img)
  pred=np.argmax(pred,axis=1)[0]
  return animals[pred]
if file:
  st.image(file,caption="Uploaded Image",width='content')
  prediction=classify(file)
  container=st.container(border=True)
  container.success(f"Prediction : {prediction}")
