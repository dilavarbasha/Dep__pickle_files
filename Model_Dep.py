#!/usr/bin/env python
# coding: utf-8

# In[1]:


import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')
import streamlit as st
import pickle


# In[2]:


log_model= pickle.load(open('log1a.pkl','rb'))


# In[3]:


std_sca= pickle.load(open('std1a.pkl','rb'))


# In[6]:


st.title('Model Deployment using Logistic Regresion')


# In[5]:


def user_input_parameters():
    CLMSEX= st.sidebar.radio('Select your Gender',('Male','Female'))
    CLMINSUR= st.sidebar.selectbox('Enter Insurance Details, Yes-1,No-0',[0,1])
    SEATBELT= st.sidebar.selectbox('Enter Seatbelt Details, Yes-1,No-0',[0,1])
    CLMAGE= st.sidebar.slider('Select your age',1,100)
    LOSS= st.sidebar.number_input('Enter the loss')
    dict1= {'CLMSEX':CLMSEX,'CLMINSUR':CLMINSUR,'SEATBELT':SEATBELT,'CLMAGE':CLMAGE,'LOSS':LOSS}
    features= pd.DataFrame(dict1,index=[0])
    features['CLMSEX']= features['CLMSEX'].map({'Male':1,'Female':0})
    features[['CLMAGE','LOSS']]= std_sca.transform(features[['CLMAGE','LOSS']])
    return features
df= user_input_parameters()
pred=log_model.predict(df)
pred_prob=log_model.predict_proba(df)
button= st.button('Predict')
if button is True:
    st.subheader('Prediction')
    st.write('Eligible' if pred_prob[0][1]>=0.5 else 'Not Eligible')
    st.subheader('Predicted Prob')
    st.write(pred_prob)    


# In[ ]:





# In[ ]:





# In[ ]:




