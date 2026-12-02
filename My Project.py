#!/usr/bin/env python
# coding: utf-8

# ##step1-Understand the problem
# | Question | Answer |
# |---|---|
# |Target|**winner**-winning IPL team|
# |Task|**Classification**-Predicting a category|
# |Feature|team1, team2,venue,toss_winner,toss_decission|
# |Model|Random Forest Classifier|
# |User|Cricket fans and analysis|

# In[2]:


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score,classification_report


# In[3]:


df=pd.read_csv("C:\\Users\\Dell\\Downloads\\matches (1).csv")
print(df.shape)
df.head()


# In[4]:


print("Dataset shape:",df.shape)

print("\n Coumns names:")
print(df.columns)

print("\nMissing Values:")
print(df.isnull().sum())


# In[5]:


data=df[
    ["team1",
    "team2",
    "venue",
    "toss_winner",
    "toss_decision",
    "winner"]
].copy()
data.head()


# In[6]:


data=data.dropna()
data.isnull().sum()


# In[7]:


data=data[
    (data["team1"]!=data["team2"])&
    (data["winner"].isin(
    pd.concat([
        data["team1"],
        data["team2"]
    ]).unique()))
]
print("cleaned Dataset:",data.shape)


# In[12]:


plt.figure(figsize=(12,6))
sns.countplot(
data=data,
y="winner",
order=data["winner"].value_counts().index)
plt.title("IPL Matches Won By Each Team")
plt.xlabel("Number of wins")
plt.ylabel("Team")
plt.show()


# In[8]:


plt.figure(figsize=(12,6))
data["venue"].value_counts().head(10).plot(
kind="bar")
plt.title("Top 10 IPL Match Venues")
plt.xlabel("Venue")
plt.ylabel("Number of Matches")
plt.xticks(rotation=45)
plt.show()


# In[9]:


x=data[
    ["team1",
    "team2",
    "venue","toss_winner",
    "toss_decision"]
]
y=data["winner"]
print("Feature")
display(x.head())
print("Target:")
display(y.head())


# In[10]:


x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.20,random_state=42)
print("training Data:",x_train.shape)
print("Testing Data:",x_test.shape)


# In[12]:


plt.figure(figsize=(10,5))
plt.hist(
    df["total_runs"].dropna(),
    bins=15,
    edgecolor="black")
plt.title("IPL Match Total Runs Distribution")
plt.xlabel("Total Runs")
plt.ylabel("Number of Matches")
plt.show()


# In[14]:


model=Pipeline([
    ("preprocessor",preprocessor),
    ("classifier",RandomForestClassifier(
    n_estimators=100,
    random_state=42))
])


# In[44]:




