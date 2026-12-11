#under R 4.4.2
#research questions:
# Which factors best predict expensive Airbnb listings in New York City, 
# and which classification model performs best in predicting prices?"
#----------------------------------------------------------------------------------------------------------------------------------------------

#necessary packages(xgboost may have to downloaded if code doesnt run)
library(nnet)
library(xgboost)
library(effects)
library(car)
library(readxl)
library(pROC)
library(ggplot2)
library(tidyr)
NYC_BNB <- read_excel("C://Users/jiayu/Downloads/AB_NYC_2019.xlsx")

#Data checks (EDA)

#if data matches excel sheet and if its loaded in properly
summary(NYC_BNB)
str(NYC_BNB)

#check how many duplicates they're 
sum(duplicated(NYC_BNB))
#results show zero so no duplicates found

#check any missing data
colSums(is.na(NYC_BNB))
#there 22 missing host names but since its the only variable thats not a predictor so we don't really care
#as it host name doesn't affect our output for Glms
#The others are predictors and they all show zero meaning no missing data is there and we can proceed with the analysis

#checking numerical values
num_cols <- sapply(NYC_BNB, is.numeric)
names(NYC_BNB)[num_cols] 
#so neighborhoods ,neighborhood groups,room type and host name are not numerical data

#Check if categorical data contain too many unique types or are not predictors
sapply(NYC_BNB, function(x) length(unique(x)))
#we can see that neighborhood group has 221 unique types,so to prevent over fitting we drop it
#we can see host name is not a predictor so we also drop that too as it provides no valuable output
# we will keep neighborhood group and room type as they only have 5 and 3 unique types respectively

#From the current data given we'll use a gamma function to fit our model .
#however gamma cannot compute value of zero in the response variable(price)
#we'll only remove zero from price if there is any

#check if price has zero (if they were given a free stay perhaps?or won a voucher?)
sum(NYC_BNB$price==0)
#we see 11 zeros which is quite marginal so removing it wont affect our output that much as we have 48895 observation in total.

#Data loading the factors in and invalidating free stays
# data loading is used so we dont need to type factor every time we type a variable thats classified as a factor
NYC_BNB$room_type<-factor(NYC_BNB$room_type)
NYC_BNB$neighbourhood_group<-factor(NYC_BNB$neighbourhood_group)
NYC_BNB$last_review_num<-as.numeric(as.Date(NYC_BNB$last_review))
NYC_BNB_pos<-subset(NYC_BNB,price>0)
NYC_BNB$last_review_num <- as.numeric(as.Date(NYC_BNB$last_review))# we'11 convert the dates to numeric value


#------------------------------------------------------------------------------------------------------------------------------
#Fitting the regression model first 
#then a classification glm model
#---------------------------------------------------------------------------------------------------------------------------------
#1.GLM (gamma)regression
#This provides some context on the data 
#well move onto classification after this
#So before we know the price, can we predict whether a listing will be 'Expensive' based only on its features?
#fit gamma GLM

model_with_all<-glm(price~neighbourhood_group+room_type+
minimum_nights+availability_365+calculated_host_listings_count+
number_of_reviews+reviews_per_month+last_review_num+latitude+longitude,
family=Gamma(link="log"),data=NYC_BNB_pos)
summary(model_with_all)
#we can see that minimum nights (p=0.687) and review per month (p=0.709) are insignificant as 
#p >0.05 so we drop these 2 predictors

#check multicollinearity
drop1(model_with_all,test="Chisq")
vif(model_with_all)
#all are within acceptable range as GVIF^(1/(2Df)) < √5=2.24

#fit our second model without the insignificant predictors
model_refined<-glm(price~neighbourhood_group+room_type+availability_365+calculated_host_listings_count+
number_of_reviews+last_review_num+latitude+longitude,family=Gamma(link="log"),data=NYC_BNB_pos)
summary(model_refined)
drop1(model_refined,test="Chisq")
vif(model_refined)
#we can see all 8 predictors have significant correlation with the price as p<0.001 tested by likelihood test.

#we'll use a random variable (Bronx) to see the price differences among these neighborhood groups
#plotting a bar chart to show the difference
par(mar=c(5,14,3,2))
coefs<-summary(model_refined)$coefficients
est<-coefs[grep("neighbourhood_group",rownames(coefs)),"Estimate"]
pct<-(exp(est)-1)*100
pct["Bronx"]<-0
names(pct)<-sub(".*group","",names(pct))
barplot(pct,horiz=TRUE,las=1,col="blue",xlab="%change in price (vsBronx)",main="Price effect by borough",
cex.names=0.9,xaxp=c(-60,30,20))
abline(v=0,lty=2)
#we can see staten island is roughly 60% cheaper than Bronx and Manhattan being around 30% more
#expensive than the bronx
#we can also see brooklyn and queens are marginally different from Bronx prices both roughly under 10% difference

#now lets explore room type price differences
par(mar=c(5,14,3,2))
coefs<-summary(model_refined)$coefficients
est<-coefs[grep("room_type",rownames(coefs)),"Estimate"]
pct<-(exp(est)-1)*100
pct["Entire home/apt"]<-0
names(pct)<-sub(".*room_type","",names(pct))
barplot(pct,horiz=TRUE,las=1,col="red",xlab="%changeinprice(vsEntireHome)",main="PriceeffectbyRoomType",cex.names=0.9,xaxp=c(-70,10,8))
abline(v=0,lty=2)
# we can see that entire homes are the most expensive type to purchase
#shared rooms are around 65% cheaper and private rooms are roughly 54% cheaper than entire homes.


#now lets explore the continuous predictors e.g longitude,latitude,number of reviews and last reviewed,
#availability and numbers of host listings

#we growing to plot a graph showing the trends of prices
par(mfrow=c(2,2), mar=c(4,4,3,1))

# 1. Number of Reviews
plot(effect("number_of_reviews", model_refined), 
main="Reviews", xlab="Number of Reviews", ylab="Predicted Price ($)", grid=TRUE)

#The blue line is the predicted price and blue shade is the 95% confidence interval.
#the black lines at the bottom shows the amount reviews are made at a certain price on the review intervals. #(data clusters)
#The predicted value follows a downward trend with blue shade so there a clear correlation between volume of reviews 
#and price
#An Airbnb with with 0 reviews is likely to cost closely to $138 while one that has 600 reviews is likely to 
#have predicted cost of $70 and wider range between roughly $90 and $60
#This may just be because of consumer behavior where majority will seek out cheapest alternatives causing
#larger volume of reviews

#2. Availability
plot(effect("availability_365", model_refined), 
main="Availability", xlab="Days Available", ylab="Predicted Price ($)", grid=TRUE)

#predicted prices now follows an upward trend which is the complete opposite of volume of reviews.
#As availability increases price increases .
#the CI is much tighter showing more accurate predictions
#we can also see the black lines spread evenly indicating strong linear relationship and reducing margin of error.
#listing for zero days cost roughly $118 but 365 day availability increases the price by $60 
# this may be due to higher standards of accommodation making it more desirable


# 3. Latitude
plot(effect("latitude", model_refined), 
main="Latitude", xlab="Latitude (North-South)", ylab="Predicted Price ($)", grid=TRUE)

#we see a downward trend and more tighter pricing range at the midpoint.
#tighter CI at the midpoint could suggest more data was fed at around 40.7 latitude which perhaps could also suggest
#majority of Airbnb are hosted in this latitude.
#interestingly lower latitude tends to be more expensive compared to higher latitude 
#This could mean cost of living is perhaps more expensive in the north oppose to southern areas


# 4. Longitude
plot(effect("longitude", model_refined), 
main="Longitude", xlab="Longitude (East-West)", ylab="Predicted Price ($)", grid=TRUE)
#longitude also shows similar findings to latitude ,however pricing is more precise 
#we can also see western parts of new york have cheaper prices indicating eastern side have a much higher cost of living.

#regression summary
#we can roughly pinpoint eastern northern areas of new York are the more likely to be expensive to rent an AIR bnb
#oppose to southern east.
#volume of reviews can also tell us a strong price demand trade off.
#price will increase as availability increases
#shared rooms are the cheapest closely followed by private rooms and entire homes being the most expensive

#----------------------------------------------------------------------------------------------------------------------------
#1.classification model GLM
#--------------------------------------------------------------------------------------------------------------------------------

#Now we determine whats expensive using classification
#ill use the median as a neutral price.
#verdicts in classification may differ from regression results
#so thats what we are going to test
# unlike regression classification will determine wheather something will be listed as expensive or not
#by just looking at the non price predictors 

median_price<-median(NYC_BNB$price,na.rm=TRUE)
NYC_BNB$is_expensive<-as.factor(ifelse(NYC_BNB$price>median_price,1,0))
class_data<-NYC_BNB[,c("is_expensive","neighbourhood_group","room_type","availability_365","calculated_host_listings_count","number_of_reviews","last_review_num","latitude","longitude")]
class_data<-na.omit(class_data)

#This is the median price($106) so prob >0.5 indicate is higher than $106 is classed as expensive and vice versa
print(paste0("MedianPrice:$",median_price))



#Now we train the data 70/30 split.
#70% of data will be tested while 30% is untrained and unseen to increase reproducibility
#we do this so we force the data to predict unseen data making sure its not just memorizing patterns.
#this tests the models predicting accuracy
#we'll also set seed to further produce reproducibility, this helps testing to be consistent
#as R doesn't know to value randomness
set.seed(10000)
train_index<-sample(1:nrow(class_data),0.7*nrow(class_data))
train<-class_data[train_index,]
test<-class_data[-train_index,]
#-----------------------------
#Fitting GLM binomial
#----------------------------
#As said before we'll drop host name and neighborhood groups to prevent over fitting and random noise effects
logit_model<-glm(is_expensive~neighbourhood_group+room_type+availability_365+
calculated_host_listings_count+number_of_reviews+last_review_num+latitude+longitude,family=binomial(link="logit"),data=train)
pred_probs<-predict(logit_model,newdata=test,type="response")
pred_classes<-ifelse(pred_probs>0.5,1,0)
actual_classes<-as.numeric(as.character(test$is_expensive))
accuracy<-mean(pred_classes==actual_classes)

summary(logit_model)
#from classification binomial logistics we notice that private room has a large z test value of -97
#so using odd ratios lets see what this means

#coefficient for Private Room
coef_private<-coef(logit_model)["room_typePrivate room"]

#Odds Ratio (exp of the coefficient)
#This measures how strongly a feature is associated with the outcome
odds_ratio<-exp(coef_private)

#calculating likelihood 
percent_less<-(1-odds_ratio)
print((percent_less))
#logistic glm reveals private rooms odds of being expensive are about 96% lower than for entire homes
exp(coef(logit_model))

#we also discover that in classification that number of reviews is labelled as insignificant(large p value from summary table)
#but labelled as significant in regression
#so with classification it proves number of reviews actually has little to no effect on the prices 
#despite correlation shown in regression. 
#This could perhaps be a coincidence which regression fails to spot
#other z test values of numerical predictors remain below p=0.001 or close to it showing 
#that the their correlations with price are still valid

#now lets take the rmse ,AUC and accuracy from this to then compare to our next classification which we'll look at later below
pred_probs<-predict(logit_model,newdata=test,type="response")
rmse_glm<-sqrt(mean((actual_classes-pred_probs)^2))
actual_classes_auc <- as.numeric(as.character(test$is_expensive))
roc_glm <- roc(actual_classes_auc, pred_probs)
auc_glm <- auc(roc_glm)
print(paste("LogisticGLM AUC:", round(auc_glm, 4)))
print(paste("LogisticGLMRMSE:", round(rmse_glm, 5), "| LogisticGLMAccuracy:", round(accuracy * 100, 2), "%"))

#Root mean squared error calculates the magnitude of prediction errors
#Binary glm produces a root mean squared error of 0.36 which shows its better than random guessing
#if RMSE=0.5 then that would mean data was randomly guessed
#we also have an accuracy of 82% showing it predicted the unseen data correct 82% of the time
#we also have an AUC value of 0.8909
#AUC is the probability that the model ranks a randomly chosen positive example higher than a randomly chosen negative example.
#so  if you pick a random expensive listing and a random cheap listing, the model gives the expensive one 
#the higher predicted probability
#so 0.8909 makes this a strong classifier
#-------------------------------------------------------------------------------------------------------------
#2. Now using Xgboost classification (a specific type of gradient boosting)
#----------------------------------------------------------------------------------------------------------------
#unlike glm logistics ,xgboost is more powerful and doesn't require heavily on numerical interpretations. 
#glm assumes linear relationships but xgboosting act as a non linear classification model instead.
#As we have 48895 observations for each 12 predictors we can utlise gradient boosting implemented in xgboost
#because gradient boosting is superior approach to handling extremely large data sets therefore its highly suitable
#for our data set
#xg boost will create hundreds of sequential trees ,each new tree will correct the previous trees
#residual errors

#training the data to tune it to prevent over fitting
#turn data frame to a numeric value by using matrixes 
#because xgboost cnnot read text
x_train<-model.matrix(is_expensive~.-1,data=train)
y_train<-as.numeric(as.character(train$is_expensive))
x_test <- model.matrix(is_expensive~.-1, data=test)
y_test <- as.numeric(as.character(test$is_expensive))

#data is nowbeing trained
train_matrix<-xgb.DMatrix(data=x_train,label=y_train)

xgb_params<-list(objective="binary:logistic")

#setting seed to increase reproducibility
set.seed(10000)

cv_results<-xgb.cv(params=xgb_params,data=train_matrix,nrounds=500,nfold=10,early_stopping_rounds=20,verbose=0)
#CV splits the training data into 10 parts(k folds). It trains on 9 parts and tests on the 1 remaining part, 
#rotating through all 10 parts. 
#This ensures the model isn't just lucky on one specific split.
#model will trains 90% of the model and only validates 10%, this will further enhance the nature of how good 
#Xg boosting is when it comes to predicting prices by solely looking at other variables
#It'll run through 500 trees max and will stop if accuracy doesn't improve after 20 trees
#we are training this data from 70% of the training data from before

best_trees<-which.min(cv_results$evaluation_log$test_logloss_mean)
print(paste0("BestNumberofTrees:",best_trees))
#cV shows 32 is in fact the optimal trees needed 
#This shows xgboosting doesnt need 500 trees to predict accurately meaning its learning
#the data at fast rate


final_model<-xgb.train(params=xgb_params,data=train_matrix,nrounds=best_trees,verbose=0)
test_matrix<-xgb.DMatrix(x_test)
cv_probs<-predict(final_model,test_matrix)

cv_classes<-as.numeric(cv_probs>0.5)
# prediction of the probabilities, like said before prob of>0.5 means expensive otherwise cheap

#To further verify if anything else might distort the output ill use AUC which will measure
#how well model separates expensive from cheap from calculating area under the curve.
#AUC= 0.5 means random guessing ,value closer to 1 implies no random guessing and the model is near perfect

print(paste0("Trees:", best_trees,"|Accuracy:", round(mean(cv_classes==y_test)*100, 2)
             ,"|RMSE:", round(sqrt(mean((y_test-cv_probs)^2)), 4),"|AUC:", round(as.numeric(auc(roc(y_test,cv_probs,quiet=TRUE))),4)))

#we can see data accuracy is at 84.1% with a RMSE of 0.338 a 2% improvement from the previous classification
#This mean xgboosting has predicted 84.1% of the  unseen data correctly
#it also has an AUC value of 0.9168 making it more superior in
#--------------------------------------------------------------------------------------
#neural network(Deep learning)
#-------------------------------------
#MAY HAVE TO WAIT A FEW SECONDS (roughly 5-10 seconds)

#neural network
#unlike boosting or glm ,neural network doesn't use trees or linear assumptions to predict data
#instead it uses layers of interconnected nodes to learn patterns through out the entire model.
#However like xgbooting neural netowrk is another option we can use to handle large datasets 
#Therefore its a viable option for modelling this research.

#We Scale the numeric predictors as neural networks works on a gradient descent
#this prevent data leakage and makes sure data doesn't secretly influence how model learns.

num_cols<-c("availability_365","calculated_host_listings_count","number_of_reviews","last_review_num","latitude","longitude")

#take the mean and standard deviation
mu<-colMeans(train[,num_cols]); sdv<-apply(train[,num_cols],2,sd)

#train the data
train_s<-as.data.frame(train); test_s<-as.data.frame(test)
train_s[,num_cols]<-scale(train[,num_cols],center=mu,scale=sdv)
test_s[,num_cols]<-scale(test[,num_cols],center=mu,scale=sdv)

#we'll create 10 hidden neurons , each neuron will leanr a different complex pattern
# we'll also loop the data 500 times to learn 
#we set trace to false to prevent crashes as the code will list all the progress it made whihc will take a while to finish
set.seed(10000)
nn_model2<-nnet(is_expensive~.,data=train_s,size=10,decay=0.01,maxit=500,trace=FALSE)

#This will now generate the probabilities for RMSE ,AUC and accurancy
nn_probs2<-as.numeric(predict(nn_model2,newdata=test_s,type="raw"))
nn_acc<-mean((nn_probs2>0.5)==y_test)*100
nn_rmse<-sqrt(mean((y_test-nn_probs2)^2))
nn_auc<-as.numeric(auc(roc(y_test,nn_probs2,quiet=TRUE)))

# results
print(paste0("NeuralNetwork|Accuracy:",round(nn_acc,2),"%|RMSE:",round(nn_rmse,4),"|AUC:",round(nn_auc,4)))

#comparing results
#building plot
glm_acc<-mean(pred_classes==actual_classes)*100
glm_rmse<-sqrt(mean((actual_classes-pred_probs)^2))
xgb_acc<-mean(cv_classes==y_test)*100
xgb_rmse<-sqrt(mean((y_test-cv_probs)^2))

glm_auc<-as.numeric(auc(roc(actual_classes,pred_probs,quiet=TRUE)))
xgb_auc<-as.numeric(auc(roc(y_test,cv_probs,quiet=TRUE)))
nn_auc<-as.numeric(auc(roc(y_test,nn_probs2,quiet=TRUE)))

df_all<-data.frame(
Model=c("GLM","XGBoost","NeuralNet"),
Accuracy=c(glm_acc,xgb_acc,nn_acc)/100,
RMSE=c(glm_rmse,xgb_rmse,nn_rmse),
AUC=c(glm_auc,xgb_auc,nn_auc))
df_long<-pivot_longer(df_all,cols=c("Accuracy","RMSE","AUC"),names_to="Metric",values_to="Score")
ggplot(df_long,aes(x=Model,y=Score,fill=Metric))+
geom_bar(stat="identity",position="dodge",width=0.7)+
geom_text(aes(label=round(Score,3)),position=position_dodge(width=0.7),vjust=-0.5,size=3)+
scale_fill_manual(values=c("lightgreen","steelblue","red"))+
labs(title="Model Comparison: Accuracy vs RMSE vs AUC",y="Score(0to1Scale)",x="")+
theme_minimal()

total_obs <- nrow(class_data)
print(paste0("Total Observations: ", total_obs))



#Summary of results among classifcaion models
#from the results we can clearly see xgboosting dominating in predicting data without being given whether the price 
#is above $106 or not.
#It has a 84% accuracy and 91.7% AUC with the lowest RMSE of 0.339 proving its the best for larger data set predictions
#The difference however is marginal and all models perform similarly and all produce solid results
#Therefore not much can be said about their weaknesses or strengths
#These results were however expected as xgboost does specialise in handling large data sets better especially ones 
#that have 48895 observations 
#while neural network works with large data, it fails to surpass xgboost .This could possibly mean
# mean that the dataset is too correlated? As neural network generally fails to capture
#patterns that decision trees or logistic regression fails to spot.
#We can conclude xgboosting is the better classification model among glms and neural networks


##github URL
#https://github.com/jiayuanchen689-lab/Machine-learning-project-NYC-airbnb/blob/75e436e2f6e0c1f56e15e727167f112e836ab3b0/nyc%202019%20project.R