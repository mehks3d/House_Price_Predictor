#!/usr/bin/env python
# coding: utf-8

# In[1]:


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# In[2]:


df = pd.read_csv("House_Data.csv")


# In[3]:


df


# In[4]:


df.drop(columns=['area_type','availability','society'],inplace=True)


# In[5]:


df


# In[6]:


df.info()


# In[7]:


df.isnull().sum()


# In[8]:


# Fill missing balcony and bath values with the median
df.fillna({'balcony': df['balcony'].median(),
           'bath': df['bath'].median()},
          inplace=True)

# Drop any remaining rows with missing values (like the single 'location' NaN)
df.dropna(inplace=True)


# In[9]:


df.info()


# In[10]:


df.isnull().sum()


# In[11]:


df.shape


# In[12]:


df.head()


# In[13]:


df.location.value_counts()


# * The couple of location having only one entry and some have many entries. 
# * So this make the location data very imbalanced & feeding this kind of data to a Machine Learning model it may not give accurate results.
# * So we have to do data balancing.

# In[14]:


df['location'] = df['location'].apply(lambda x: x.strip())


# In[15]:


df.location.value_counts()


# In[16]:


location_stats= df.groupby('location')['location'].agg('count').sort_values(ascending=False)


# In[17]:


location_less_than_10_entries = location_stats[location_stats <= 10]


# In[18]:


location_less_than_10_entries


# In[19]:


df['location'] = df['location'].apply(lambda x:'other' if x in location_less_than_10_entries else x)


# In[20]:


df['location'].value_counts()


# * Now here we see 2882 rows have location as other and remaining as they are

# In[21]:


df['size'].unique()


# In[22]:


df['bedrooms'] = df['size'].apply(lambda x:x.split(' ')[0])


# In[23]:


df['bedrooms'] = pd.to_numeric(df['bedrooms'])


# In[24]:


df


# In[25]:


df.total_sqft.unique()


# In[26]:


def clean(sqft):
    tokens = sqft.split('-')
    if len(tokens)==2:
        return (float(tokens[0]) + float(tokens[1]))/2
    else:
        try:
            return float(sqft)
        except:
            return None


# In[27]:


df['total_sqft'] = df['total_sqft'].apply(clean)


# In[28]:


df.total_sqft.unique()


# In[29]:


df.fillna({'total_sqft': df['total_sqft'].median()},inplace=True)


df.dropna(inplace=True)


# In[30]:


df.isnull().sum()


# In[31]:


df.describe()


# In[32]:


df['sqft_per_bedrm'] = df['total_sqft']/df['bedrooms']


# In[33]:


df


# In[34]:


df.sqft_per_bedrm.describe()


# In[35]:


df2 = df[df['sqft_per_bedrm']>=300]


# In[36]:


df2


# In[37]:


df2['price_per_sqft'] = round(df2['price']*100000/df2['total_sqft'],2)


# In[38]:


df2


# In[39]:


df2.price_per_sqft.describe()


# * So the min value is 267 per ft.
# * So its look like a outlier . 
# * So remove it and take a minimumn of 2000 per ft.

# In[40]:


df3 = df2[df2['price_per_sqft']>=2000]


# In[41]:


df3


# In[42]:


df3.drop(columns = ['size','sqft_per_bedrm','price_per_sqft'], axis = 1, inplace = True)


# In[43]:


df3


# In[44]:


from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.compose import make_column_transformer


# In[45]:


col_trans = make_column_transformer((OneHotEncoder(sparse_output=False),['location']),remainder = 'passthrough')

lr = LinearRegression()
scaler = StandardScaler()

model = make_pipeline(col_trans,scaler,lr)


# In[46]:


X = df3.drop(columns=['price'])
y = df3['price']


# In[47]:


X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.2,random_state=2)


# In[48]:


model.fit(X_train,y_train)


# In[49]:


from sklearn.metrics import r2_score, mean_squared_error
y_pred = model.predict(X_test)
r2 = r2_score(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
print("R2 : ",r2)
print("MSE : ",mse)
rmse = mean_squared_error(y_test, y_pred, squared=False)
print("RMSE : ", rmse)


# * mean_squared_error gives MSE (squared units) → e.g., if price is in Lakhs, MSE will be in (Lakhs²).
# 
# * To make it more interpretable, we should also print RMSE:

# In[50]:


input = pd.DataFrame([['Electronic City Phase II',2000.0,3.0,2.0,3]],columns=['location','total_sqft','bath','balcony','bedrooms'])


# In[51]:


model.predict(input)


# In[52]:


import pickle as pkl
pkl.dump(model,open('House_Price_Prediction.pkl','wb'))


# In[53]:


df3.to_csv('Cleaned_House_Data.csv')

