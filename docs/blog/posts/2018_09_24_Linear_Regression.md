---
title: "Linear Regression"
date:
  created: 2018-09-24
  updated: 2026-12-10
authors:
  - sudhir
pinned: true
tags:
  - Machine Learning
  - Data Science
  - Linear Regression
  - Normal Equation
  - Cost Function
description: "Machine Learning, Linear Regression, Data Science, Normal Equation, Cost Function"
---

# Linear Regression

We will build a Linear regression model for Medical cost dataset. The dataset consists of age, sex, BMI(body mass index), children, smoker and region feature, which are independent and charge as a dependent feature. We will predict individual medical costs billed by health insurance.

<!-- more -->

# Definition & Working principle
Let's build model using **Linear regression**.

Linear regression is a **supervised learining** algorithm used when target / dependent variable  **continues** real number. It establishes relationship between dependent variable $y$ and one or more independent variable $x$ using best fit line.   It work on the principle of ordinary least square $(OLS)$ / Mean square errror $(MSE)$. In statistics $OLS$ is method to estimated unkown parameter of linear regression function, it's goal is to minimize sum of square difference between observed dependent variable in the given data set and those predicted by linear regression fuction. 

## Hypothesis representation

We will use $\mathbf{x_i}$ to denote the independent variable and $\mathbf{y_i}$ to denote dependent variable. A pair of $\mathbf{(x_i,y_i)}$ is called training example. The subscripe $\mathbf{i}$ in the notation is simply index into the training set. We have $\mathbf{m}$ training example then $\mathbf{i = 1,2,3,...m}$.

The goal of supervised learning is to learn a *hypothesis function* that estimates
$y$ from $x$. For simple (univariate) linear regression, the hypothesis is:

$$
h_\theta(x_i) = \theta_0 + \theta_1 x_i
$$

Here, $\theta_0$ and $\theta_1$ are the model parameters.

For **multiple linear regression**, let $x_{ij}$ be feature $j$ of example $i$.
With $n$ features, the hypothesis is:

$$
h_\theta(x_i) = \theta_0 + \sum_{j=1}^{n} \theta_j x_{ij}
$$

Here, $m$ is the number of training examples and $n$ is the number of
independent features.


## Import Library and Dataset
Now we will import couple of python library required for our analysis and import dataset 


```python
# Import library
import pandas  as pd #Data manipulation
import numpy as np #Data manipulation
import matplotlib.pyplot as plt # Visualization
import seaborn as sns #Visualization
plt.rcParams['figure.figsize'] = [8,5]
plt.rcParams['font.size'] =14
plt.rcParams['font.weight']= 'bold'
plt.style.use('seaborn-whitegrid')
```


```python
# Import dataset
path ='dataset/'
#path = '../input/'
df = pd.read_csv(path+'insurance.csv')
print('\nNumber of rows and columns in the data set: ',df.shape)
print('')

#Lets look into top few rows and columns in the dataset
df.head()
```

    
    Number of rows and columns in the data set:  (1338, 7)
    





<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>age</th>
      <th>sex</th>
      <th>bmi</th>
      <th>children</th>
      <th>smoker</th>
      <th>region</th>
      <th>charges</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>19</td>
      <td>female</td>
      <td>27.900</td>
      <td>0</td>
      <td>yes</td>
      <td>southwest</td>
      <td>16884.92400</td>
    </tr>
    <tr>
      <th>1</th>
      <td>18</td>
      <td>male</td>
      <td>33.770</td>
      <td>1</td>
      <td>no</td>
      <td>southeast</td>
      <td>1725.55230</td>
    </tr>
    <tr>
      <th>2</th>
      <td>28</td>
      <td>male</td>
      <td>33.000</td>
      <td>3</td>
      <td>no</td>
      <td>southeast</td>
      <td>4449.46200</td>
    </tr>
    <tr>
      <th>3</th>
      <td>33</td>
      <td>male</td>
      <td>22.705</td>
      <td>0</td>
      <td>no</td>
      <td>northwest</td>
      <td>21984.47061</td>
    </tr>
    <tr>
      <th>4</th>
      <td>32</td>
      <td>male</td>
      <td>28.880</td>
      <td>0</td>
      <td>no</td>
      <td>northwest</td>
      <td>3866.85520</td>
    </tr>
  </tbody>
</table>
</div>



The dataset has 1,338 rows and seven columns: six input features (`age`,
`sex`, `bmi`, `children`, `smoker`, and `region`) and the target (`charges`).
Thus, $m=1338$ and $n=6$. The multiple linear regression hypothesis is:

$$
h_\theta(x_i) = \theta_0 + \theta_1 x_{i1} + \theta_2 x_{i2}
+ \theta_3 x_{i3} + \theta_4 x_{i4} + \theta_5 x_{i5}
+ \theta_6 x_{i6}
$$

For example, the first row has age 19, sex female, BMI 27.9, zero children,
smoker yes, region southwest, and charges 16884.924. The third row has age
28, sex male, BMI 33.0, three children, smoker no, region southeast, and
charges 4449.462. These examples use one-based mathematical indexing; Python
uses zero-based indexing.

## Matrix Formulation

Represent each example as a row vector:

$$
\mathbf{x}_i = \begin{bmatrix} x_{i1} & x_{i2} & \cdots & x_{in} \end{bmatrix}
$$

Stacking the $m$ examples gives the input matrix $\mathbf{X}$:

$$
\mathbf{X} =
\begin{bmatrix}
x_{11} & x_{12} & \cdots & x_{1n} \\
x_{21} & x_{22} & \cdots & x_{2n} \\
\vdots & \vdots & \ddots & \vdots \\
x_{m1} & x_{m2} & \cdots & x_{mn}
\end{bmatrix}_{m \times n}
$$

The parameter vector and target vector are:

$$
\boldsymbol{\theta} =
\begin{bmatrix}
\theta_1 & \theta_2 & \cdots & \theta_n
\end{bmatrix}^{T},
\qquad
\mathbf{y} =
\begin{bmatrix}
y_1 & y_2 & \cdots & y_m
\end{bmatrix}^{T}
$$

Including the intercept, the vectorized hypothesis is
$\hat{\mathbf{y}} = \theta_0\mathbf{1}_m + \mathbf{X}\boldsymbol{\theta}$.




```python
""" for our visualization purpose will fit line using seaborn library only for bmi as independent variable 
and charges as dependent variable"""

sns.lmplot(x='bmi',y='charges',data=df,aspect=2,height=6)
plt.xlabel('Boby Mass Index$(kg/m^2)$: as Independent variable')
plt.ylabel('Insurance Charges: as Dependent variable')
plt.title('Charge Vs BMI');
```

![alt](../../images/linear-regression/output_7_0.png)


In above plot we fit regression line into the variables.

## Cost function

  A cost function measures how much error in the model is in terms of ability to estimate the relationship between $x$ and $y$. 
  We can measure the accuracy of our hypothesis function by using a cost function. This takes an average difference of observed dependent variable in the given the dataset and those predicted by the hypothesis function.
  
$$
J(\boldsymbol{\theta}) =
\frac{1}{m}\sum_{i=1}^{m}(\hat{y}_i-y_i)^2
= \frac{1}{m}
\lVert\tilde{\mathbf{X}}\tilde{\boldsymbol{\theta}}-\mathbf{y}\rVert_2^2
$$
To include the intercept, prepend a column of ones to the design matrix. Each
example then has $n+1$ entries:

$$
\tilde{\mathbf{x}}_i =
\begin{bmatrix}1 & x_{i1} & \cdots & x_{in}\end{bmatrix},
\qquad
\tilde{\mathbf{X}}\in\mathbb{R}^{m\times(n+1)}
$$

The augmented parameter vector is
$\tilde{\boldsymbol{\theta}} = [\theta_0,\theta_1,\ldots,\theta_n]^T$.
The dimensions are compatible: $\tilde{\mathbf{X}}$ is $m\times(n+1)$,
$\tilde{\boldsymbol{\theta}}$ is $(n+1)\times1$, and $\mathbf{y}$ is $m\times1$.
Thus, $\tilde{\mathbf{X}}\tilde{\boldsymbol{\theta}}-\mathbf{y}$ is an
$m\times1$ residual vector.

## Normal Equation

The normal equation gives the least-squares solution by setting the gradient
of the cost function to zero:

$$
\nabla_{\tilde{\boldsymbol{\theta}}}J =
\frac{2}{m}\tilde{\mathbf{X}}^T
(\tilde{\mathbf{X}}\tilde{\boldsymbol{\theta}}-\mathbf{y}) = \mathbf{0}
$$

Rearranging gives

$$
\tilde{\mathbf{X}}^T\tilde{\mathbf{X}}\tilde{\boldsymbol{\theta}}
= \tilde{\mathbf{X}}^T\mathbf{y}
$$

When $\tilde{\mathbf{X}}^T\tilde{\mathbf{X}}$ is invertible, the solution is

$$
\tilde{\boldsymbol{\theta}}
= (\tilde{\mathbf{X}}^T\tilde{\mathbf{X}})^{-1}
\tilde{\mathbf{X}}^T\mathbf{y}
$$

## Exploratory data analysis


```python
df.describe()
```




<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>age</th>
      <th>bmi</th>
      <th>children</th>
      <th>charges</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>count</th>
      <td>1338.000000</td>
      <td>1338.000000</td>
      <td>1338.000000</td>
      <td>1338.000000</td>
    </tr>
    <tr>
      <th>mean</th>
      <td>39.207025</td>
      <td>30.663397</td>
      <td>1.094918</td>
      <td>13270.422265</td>
    </tr>
    <tr>
      <th>std</th>
      <td>14.049960</td>
      <td>6.098187</td>
      <td>1.205493</td>
      <td>12110.011237</td>
    </tr>
    <tr>
      <th>min</th>
      <td>18.000000</td>
      <td>15.960000</td>
      <td>0.000000</td>
      <td>1121.873900</td>
    </tr>
    <tr>
      <th>25%</th>
      <td>27.000000</td>
      <td>26.296250</td>
      <td>0.000000</td>
      <td>4740.287150</td>
    </tr>
    <tr>
      <th>50%</th>
      <td>39.000000</td>
      <td>30.400000</td>
      <td>1.000000</td>
      <td>9382.033000</td>
    </tr>
    <tr>
      <th>75%</th>
      <td>51.000000</td>
      <td>34.693750</td>
      <td>2.000000</td>
      <td>16639.912515</td>
    </tr>
    <tr>
      <th>max</th>
      <td>64.000000</td>
      <td>53.130000</td>
      <td>5.000000</td>
      <td>63770.428010</td>
    </tr>
  </tbody>
</table>
</div>



###  Check for missing value


```python
plt.figure(figsize=(12,4))
sns.heatmap(df.isnull(),cbar=False,cmap='viridis',yticklabels=False)
plt.title('Missing value in the dataset');
```

![alt](../../images/linear-regression/output_14_0.png)



There is no missing value in the data sex

### Plots


```python
# correlation plot
corr = df.corr()
sns.heatmap(corr, cmap = 'Wistia', annot= True);
```


![alt](../../images/linear-regression/output_17_0.png)



Thier no correlation among valiables.


```python
f= plt.figure(figsize=(12,4))

ax=f.add_subplot(121)
sns.distplot(df['charges'],bins=50,color='r',ax=ax)
ax.set_title('Distribution of insurance charges')

ax=f.add_subplot(122)
sns.distplot(np.log10(df['charges']),bins=40,color='b',ax=ax)
ax.set_title('Distribution of insurance charges in $log$ sacle')
ax.set_xscale('log');
```

![alt](../../images/linear-regression/output_19_0.png)



If we look at the left plot the charges varies from 1120 to 63500, the plot is right skewed. In right plot we will apply natural log, then plot approximately tends to normal. for further analysis we will apply log on target variable charges. 


```python
f = plt.figure(figsize=(14,6))
ax = f.add_subplot(121)
sns.violinplot(x='sex', y='charges',data=df,palette='Wistia',ax=ax)
ax.set_title('Violin plot of Charges vs sex')

ax = f.add_subplot(122)
sns.violinplot(x='smoker', y='charges',data=df,palette='magma',ax=ax)
ax.set_title('Violin plot of Charges vs smoker');
```


![alt](../../images/linear-regression/output_21_0.png)



From left plot the insurance charge for male and female is approximatley in same range,it is average around 5000 bucks. In right plot the insurance charge for smokers is much wide range compare to non smokers, the average charges for non smoker is approximately 5000 bucks. For smoker the minimum insurance charge is itself 5000 bucks.


```python
plt.figure(figsize=(14,6))
sns.boxplot(x='children', y='charges',hue='sex',data=df,palette='rainbow')
plt.title('Box plot of charges vs children');
```

![alt](../../images/linear-regression/output_23_0.png)




```python
df.groupby('children').agg(['mean','min','max'])['charges']
```




<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>mean</th>
      <th>min</th>
      <th>max</th>
    </tr>
    <tr>
      <th>children</th>
      <th></th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>12365.975602</td>
      <td>1121.8739</td>
      <td>63770.42801</td>
    </tr>
    <tr>
      <th>1</th>
      <td>12731.171832</td>
      <td>1711.0268</td>
      <td>58571.07448</td>
    </tr>
    <tr>
      <th>2</th>
      <td>15073.563734</td>
      <td>2304.0022</td>
      <td>49577.66240</td>
    </tr>
    <tr>
      <th>3</th>
      <td>15355.318367</td>
      <td>3443.0640</td>
      <td>60021.39897</td>
    </tr>
    <tr>
      <th>4</th>
      <td>13850.656311</td>
      <td>4504.6624</td>
      <td>40182.24600</td>
    </tr>
    <tr>
      <th>5</th>
      <td>8786.035247</td>
      <td>4687.7970</td>
      <td>19023.26000</td>
    </tr>
  </tbody>
</table>
</div>




```python
plt.figure(figsize=(14,6))
sns.violinplot(x='region', y='charges',hue='sex',data=df,palette='rainbow',split=True)
plt.title('Violin plot of charges vs children');
```

![alt](../../images/linear-regression/output_25_0.png)




```python
f = plt.figure(figsize=(14,6))
ax = f.add_subplot(121)
sns.scatterplot(x='age',y='charges',data=df,palette='magma',hue='smoker',ax=ax)
ax.set_title('Scatter plot of Charges vs age')

ax = f.add_subplot(122)
sns.scatterplot(x='bmi',y='charges',data=df,palette='viridis',hue='smoker')
ax.set_title('Scatter plot of Charges vs bmi')
plt.savefig('sc.png');
```


![alt](../../images/linear-regression/output_26_0.png)



>From left plot the minimum age person is insured is 18 year. There is slabs in policy most of non smoker take $1^{st}$ and $2^{nd}$ slab, for smoker policy start at $2^{nd}$ and $3^{rd}$ slab.

>Body mass index (BMI) is a measure of body fat based on height and weight that applies to adult men and women. The minimum bmi is 16$kg/m^2$ and maximum upto 54$kg/m^2$

## Data Preprocessing
### Encoding
Machine learning algorithms cannot work with categorical data directly, categorical data must be converted to number.
 1. Label Encoding
 2. One hot encoding
 3. Dummy variable trap

**Label encoding** refers to transforming the word labels into numerical form so that the algorithms can understand how to operate on them.

A **One hot encoding** is a representation of categorical variable as binary vectors.It allows the representation of categorical data to be more expresive. This first requires that the categorical values be mapped to integer values, that is label encoding. Then, each integer value is represented as a binary vector that is all zero values except the index of the integer, which is marked with a 1.

The **Dummy variable trap** is a scenario in which the independent variable are multicollinear, a scenario in which two or more variables are highly correlated in simple term one variable can be predicted from the others.

By using *pandas get_dummies* function we can do all above three step in line of code. We will this fuction  to get dummy variable for sex, children,smoker,region features. By setting *drop_first =True* function will remove dummy variable trap by droping one variable and original variable.The pandas makes our life easy.


```python
# Dummy variable
categorical_columns = ['sex','children', 'smoker', 'region']
df_encode = pd.get_dummies(data = df, prefix = 'OHE', prefix_sep='_',
               columns = categorical_columns,
               drop_first =True,
              dtype='int8')
```


```python
# Lets verify the dummay variable process
print('Columns in original data frame:\n',df.columns.values)
print('\nNumber of rows and columns in the dataset:',df.shape)
print('\nColumns in data frame after encoding dummy variable:\n',df_encode.columns.values)
print('\nNumber of rows and columns in the dataset:',df_encode.shape)
```

    Columns in original data frame:
     ['age' 'sex' 'bmi' 'children' 'smoker' 'region' 'charges']
    
    Number of rows and columns in the dataset: (1338, 7)
    
    Columns in data frame after encoding dummy variable:
     ['age' 'bmi' 'charges' 'OHE_male' 'OHE_1' 'OHE_2' 'OHE_3' 'OHE_4' 'OHE_5'
     'OHE_yes' 'OHE_northwest' 'OHE_southeast' 'OHE_southwest']
    
    Number of rows and columns in the dataset: (1338, 13)


### Box -Cox transformation
A Box Cox transformation is a way to transform non-normal dependent variables into a normal shape. Normality is an important assumption for many statistical techniques; if your data isn’t normal, applying a Box-Cox means that you are able to run a broader number of tests. All that we need to perform this transformation is to find lambda value and apply the rule shown below to your variable.  
$$
y^{(\lambda)} =
\begin{cases}
\dfrac{y^\lambda - 1}{\lambda}, & \lambda \ne 0, \\
\ln(y), & \lambda = 0.
\end{cases}
$$
 The trick of Box-Cox transformation is to find lambda value, however in practice this is quite affordable. The following function returns the transformed variable, lambda value,confidence interval


```python
from scipy.stats import boxcox
y_bc,lam, ci= boxcox(df_encode['charges'],alpha=0.05)

#df['charges'] = y_bc  
# it did not perform better for this model, so log transform is used
ci,lam
```




    ((-0.01140290617294196, 0.0988096859767545), 0.043649053770664956)




```python
## Log transform
df_encode['charges'] = np.log(df_encode['charges'])
```

The original categorical variable are remove and also one of the one hot encode varible column for perticular categorical variable is droped from the column. So we completed all three encoding step by using get dummies function.

## Train Test split


```python
from sklearn.model_selection import train_test_split
X = df_encode.drop('charges',axis=1) # Independet variable
y = df_encode['charges'] # dependent variable

X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.3,random_state=23)
```

## Model building
In this step, build the model using the normal equation
$\tilde{\boldsymbol{\theta}} = (\tilde{\mathbf{X}}^T\tilde{\mathbf{X}})^{-1}
\tilde{\mathbf{X}}^T\mathbf{y}$. Add a column of ones to the original data
set to represent the intercept.


```python
# Step 1: add x0 =1 to dataset
X_train_0 = np.c_[np.ones((X_train.shape[0],1)),X_train]
X_test_0 = np.c_[np.ones((X_test.shape[0],1)),X_test]

# Step2: build model
theta = np.matmul(np.linalg.inv( np.matmul(X_train_0.T,X_train_0) ), np.matmul(X_train_0.T,y_train)) 
```


```python
# The parameters for linear regression model
parameter = ['theta_'+str(i) for i in range(X_train_0.shape[1])]
columns = ['intersect:x_0=1'] + list(X.columns.values)
parameter_df = pd.DataFrame({'Parameter':parameter,'Columns':columns,'theta':theta})
```


```python
# Scikit Learn module
from sklearn.linear_model import LinearRegression
lin_reg = LinearRegression()
lin_reg.fit(X_train,y_train) # Note: x_0 =1 is no need to add, sklearn will take care of it.

#Parameter
sk_theta = [lin_reg.intercept_]+list(lin_reg.coef_)
parameter_df = parameter_df.join(pd.Series(sk_theta, name='Sklearn_theta'))
parameter_df
```




<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Parameter</th>
      <th>Columns</th>
      <th>theta</th>
      <th>Sklearn_theta</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>theta_0</td>
      <td>intersect:x_0=1</td>
      <td>7.059171</td>
      <td>7.059171</td>
    </tr>
    <tr>
      <th>1</th>
      <td>theta_1</td>
      <td>age</td>
      <td>0.033134</td>
      <td>0.033134</td>
    </tr>
    <tr>
      <th>2</th>
      <td>theta_2</td>
      <td>bmi</td>
      <td>0.013517</td>
      <td>0.013517</td>
    </tr>
    <tr>
      <th>3</th>
      <td>theta_3</td>
      <td>OHE_male</td>
      <td>-0.067767</td>
      <td>-0.067767</td>
    </tr>
    <tr>
      <th>4</th>
      <td>theta_4</td>
      <td>OHE_1</td>
      <td>0.149457</td>
      <td>0.149457</td>
    </tr>
    <tr>
      <th>5</th>
      <td>theta_5</td>
      <td>OHE_2</td>
      <td>0.272919</td>
      <td>0.272919</td>
    </tr>
    <tr>
      <th>6</th>
      <td>theta_6</td>
      <td>OHE_3</td>
      <td>0.244095</td>
      <td>0.244095</td>
    </tr>
    <tr>
      <th>7</th>
      <td>theta_7</td>
      <td>OHE_4</td>
      <td>0.523339</td>
      <td>0.523339</td>
    </tr>
    <tr>
      <th>8</th>
      <td>theta_8</td>
      <td>OHE_5</td>
      <td>0.466030</td>
      <td>0.466030</td>
    </tr>
    <tr>
      <th>9</th>
      <td>theta_9</td>
      <td>OHE_yes</td>
      <td>1.550481</td>
      <td>1.550481</td>
    </tr>
    <tr>
      <th>10</th>
      <td>theta_10</td>
      <td>OHE_northwest</td>
      <td>-0.055845</td>
      <td>-0.055845</td>
    </tr>
    <tr>
      <th>11</th>
      <td>theta_11</td>
      <td>OHE_southeast</td>
      <td>-0.146578</td>
      <td>-0.146578</td>
    </tr>
    <tr>
      <th>12</th>
      <td>theta_12</td>
      <td>OHE_southwest</td>
      <td>-0.133508</td>
      <td>-0.133508</td>
    </tr>
  </tbody>
</table>
</div>



The parameter obtained from both the model are same.So we succefull build our model using normal equation and verified using sklearn linear regression module. Let's move ahead, next step is prediction and model evaluvation.

## Model evaluation
We will predict value for target variable by using our model parameter for test data set. Then compare the predicted value with actual valu in test set. We compute **Mean Square Error** using formula 
$$
\operatorname{MSE} = \frac{1}{m}\sum_{i=1}^{m}(\hat{y}_i-y_i)^2
$$

$R^2$ measures how much of the target's variation is explained by the model.
It is at most 1; it can be negative when predictions are worse than using the
target mean as the prediction for every example. A value of 1 indicates a
perfect fit, while 0 means the model is no better than that mean baseline.

$$
R^2 = 1 - \frac{\operatorname{SSE}}{\operatorname{SST}},
\qquad
\operatorname{SSE} = \sum_{i=1}^{m}(\hat{y}_i-y_i)^2,
\qquad
\operatorname{SST} = \sum_{i=1}^{m}(y_i-\bar{y})^2
$$

Here, $\hat{y}_i$ is the predicted value, $y_i$ is the observed value, and
$\bar{y}$ is the mean of the observed targets.


```python
# Normal equation
y_pred_norm =  np.matmul(X_test_0,theta)

#Evaluvation: MSE
J_mse = np.sum((y_pred_norm - y_test)**2)/ X_test_0.shape[0]

# R_square 
sse = np.sum((y_pred_norm - y_test)**2)
sst = np.sum((y_test - y_test.mean())**2)
R_square = 1 - (sse/sst)
print('The Mean Square Error(MSE) or J(theta) is: ',J_mse)
print('R square obtain for normal equation method is :',R_square)
```

    The Mean Square Error(MSE) or J(theta) is:  0.18729622322981862
    R square obtain for normal equation method is : 0.7795687545055323



```python
# sklearn regression module
y_pred_sk = lin_reg.predict(X_test)

#Evaluvation: MSE
from sklearn.metrics import mean_squared_error
J_mse_sk = mean_squared_error(y_pred_sk, y_test)

# R_square
R_square_sk = lin_reg.score(X_test,y_test)
print('The Mean Square Error(MSE) or J(theta) is: ',J_mse_sk)
print('R square obtain for scikit learn library is :',R_square_sk)
```

    The Mean Square Error(MSE) or J(theta) is:  0.18729622322981884
    R square obtain for scikit learn library is : 0.779568754505532


The model returns $R^2$ value of 77.95%, so it fit our data test very well, but still we can imporve the the performance of by diffirent technique. Please make a note that we have transformer out variable by applying  natural log. When we put model into production antilog is applied to the equation.

## Model Validation
In order to validated model we need to check few assumption of linear regression model. The common assumption for *Linear Regression* model are following
1. Linear Relationship: In linear regression the relationship between the dependent and independent variable to be **linear**. This can be checked by scatter ploting Actual value Vs Predicted value
2. The residual error plot should be **normally** distributed.
3. The **mean** of **residual error** should be 0 or close to 0 as much as possible
4. The linear regression require all variables to be **multivariate normal**. This assumption can best checked with Q-Q plot.
5. Linear regression assumes that there is little or no **multicollinearity**.
   For feature $j$, the variance inflation factor is
   $\operatorname{VIF}_j = \frac{1}{1-R_j^2}$, where $R_j^2$ comes from
   regressing that feature on the other features. Larger VIF values indicate
   stronger multicollinearity; thresholds such as 5 are rules of thumb.
6. **Homoscedasticity**: The data are homoscedastic meaning the residuals are equal across the regression line. We can look at residual Vs fitted value scatter plot. If heteroscedastic plot would exhibit a funnel shape pattern.


```python
# Check for Linearity
f = plt.figure(figsize=(14,5))
ax = f.add_subplot(121)
sns.scatterplot(y_test,y_pred_sk,ax=ax,color='r')
ax.set_title('Check for Linearity:\n Actual Vs Predicted value')

# Check for Residual normality & mean
ax = f.add_subplot(122)
sns.distplot((y_test - y_pred_sk),ax=ax,color='b')
ax.axvline((y_test - y_pred_sk).mean(),color='k',linestyle='--')
ax.set_title('Check for Residual normality & mean: \n Residual eror');
```

![alt](../../images/linear-regression/output_47_0.png)




```python
# Check for Multivariate Normality
# Quantile-Quantile plot 
f,ax = plt.subplots(1,2,figsize=(14,6))
import scipy as sp
_,(_,_,r)= sp.stats.probplot((y_test - y_pred_sk),fit=True,plot=ax[0])
ax[0].set_title('Check for Multivariate Normality: \nQ-Q Plot')

#Check for Homoscedasticity
sns.scatterplot(y = (y_test - y_pred_sk), x= y_pred_sk, ax = ax[1],color='r') 
ax[1].set_title('Check for Homoscedasticity: \nResidual Vs Predicted');
```

![alt](../../images/linear-regression/output_48_0.png)




```python
# Check for Multicollinearity
#Variance Inflation Factor
VIF = 1/(1- R_square_sk)
VIF
```




    4.5365619459111395


The model assumption linear regression as follows
1. In our model  the actual vs predicted plot is curve so linear assumption fails
2. The residual mean is zero and residual error plot right skewed
3. Q-Q plot shows as value log value greater than 1.5 trends to increase
4. The plot is exhibit heteroscedastic, error will insease after certian point.
5. Variance inflation factor value is less than 5, so no multicollearity.