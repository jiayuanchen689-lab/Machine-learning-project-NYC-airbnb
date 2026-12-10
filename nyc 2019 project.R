#under R 4.4.2
#research questions:
# Which factors best predict expensive Airbnb listings in New York City, and which classification model performs best?"
#----------------------------------------------------------------------------------------------

#necessary packages(xgboost may have to downloaded if code doesnt run)

library(xgboost)
library(effects)
library(car)
library(readxl)
library(pROC)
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
#as it host name doesnt affect our output for Glms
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
NYC_BNB$room_type<-factor(NYC_BNB$room_type)
NYC_BNB$neighbourhood_group<-factor(NYC_BNB$neighbourhood_group)
NYC_BNB$last_review_num<-as.numeric(as.Date(NYC_BNB$last_review))
NYC_BNB_pos<-subset(NYC_BNB,price>0)
NYC_BNB$last_review_num <- as.numeric(as.Date(NYC_BNB$last_review))# we'11 convert the dates to numeric value
#---------------------------------------------------------------
#Fitting the regression model first 
#then a classification glm model
#-------------------------------------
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
#we can see all 8 precidtors have significant correlation with the price as p<0.001 tested by likelihood test.

#we'll use a random variable (bronx) to see the price differences among these neighbourhood groups
#plotting a bar chart to show the difference
par(mar=c(5,14,3,2))
coefs<-summary(model_refined)$coefficients
est<-coefs[grep("neighbourhood_group",rownames(coefs)),"Estimate"]
pct<-(exp(est)-1)*100
pct["Bronx"]<-0
names(pct)<-sub(".*group","",names(pct))
barplot(pct,horiz=TRUE,las=1,col="blue",xlab="%change in price (vsBronx)",main="Price effect by City",
cex.names=0.9,xaxp=c(-60,30,20))
abline(v=0,lty=2)
#we can see staten island is roughly 60% cheaper than Bronx and Manhattan being around 30% more
#expensive than the bronx
#we can also see brooklyn and queens are marginally different from Bronx prices both roughly under 10% diffrence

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
#shared rooms are the cheapest closely followed by private rooms and entire homes neing the most expensive

#------------------------------
#classification model GLM
#------------------------------

#Now we determine whats expensive  based on the data 
#ill use the median as a neutral price
#ill also further verify if the regression data is correct ans see if theirs other reasons 
#to explain the effect on prices

median_price<-median(NYC_BNB$price,na.rm=TRUE)
NYC_BNB$is_expensive<-as.factor(ifelse(NYC_BNB$price>median_price,1,0))
class_data<-NYC_BNB[,c("is_expensive","neighbourhood_group","room_type","availability_365","calculated_host_listings_count","number_of_reviews","last_review_num","latitude","longitude")]
class_data<-na.omit(class_data)


#Now we train the data 70/30 split.
#70% of data will be tested while 30% is untrained and unseen to increase reproducibility
#we'll also set seed to further produce reproducibility
set.seed(10000)
train_index<-sample(1:nrow(class_data),0.7*nrow(class_data))
train<-class_data[train_index,]
test<-class_data[-train_index,]

#Fitting GLM binomial

#As said before we'll drop host name and neighborhood groups to prevent overfitting and random noise effects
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

#we also discover that in classification number of reviews is labelled as insignificant(p value from summary table)
#but labelled as significant in regression
#so with classification it proves number of reviews actually has little to no effect on the prices 
#despite correlation shown in regression. 
#This could perhaps be a coincidence 
#other z test values of numerical predictors remain below p=0.001 or close to it showing 
#that the their correlations with price are still valid


#now lets take the rmse and accuracy from this to then compare to our next classification which we'll look at later below
pred_probs<-predict(logit_model,newdata=test,type="response")
rmse_glm<-sqrt(mean((actual_classes-pred_probs)^2))
cat("LogisticGLMRMSE:",round(rmse_glm,5),"\n")
cat("LogisticGLMAccuracy:",round(accuracy*100,2),"%\n")


#it produces a root mean squared error of 0.36 which shows its better than random guessing
#if RMSE=0.5 then that would mean data was randomly guessed
#we also have an accuracy of 82%

#---------------------------------------
#2. Now using Xgboost classification
#--------------------------------------
#unlike glm ,xgboost is more powerful and doesn't require heavily on numerical interpretations 
#glm assumes linear relationships act as a non linear classification model instead
#xg boost will create hundreds of sequential trees ,each new tree will correct the previous trees
#residual errors

  
#1.Convert existing train/test data to matrices
#This is done because xgboost cannot read text
#we'll also use the split training data worked out from logistics

x_train<-model.matrix(is_expensive~.-1,data=train)
y_train<-as.numeric(as.factor(train$is_expensive))-1
x_test<-model.matrix(is_expensive~.-1,data=test)
y_test<-as.numeric(as.factor(test$is_expensive))-1


#how many trees should we include in our model?
#ill set loop to test different tree sizes to see which has highest accuracy
#this will allow the model represent at what tree size is roughly the best at generalising to new, unseen data.

for(n in c(50,100,150,200,300)){
modelxg<-xgb.train(params=list(objective="binary:logistic"),data=xgb.DMatrix(x_train,label=y_train),nrounds=n,verbose=0)
preds<-predict(modelxg,newdata=xgb.DMatrix(x_test))
class<-ifelse(preds>0.5,1,0)
acc<-mean(class==y_test)*100
rmse<-sqrt(mean((y_test-preds)^2))
print(paste0("Trees:",n,"|Accuracy:",round(acc,3),"|RMSE:",round(rmse,4)))}

#we see around 50-100 trees is optimal 
#we can also see that theirs a drop in accuracy at 150 trees from 100 trees
#and a much larger increase in RMSE from 100 to 150
#compared to 50 trees to 150 trees.

model_optimal<-xgb.train(params=list(objective="binary:logistic"),data=xgb.DMatrix(x_train,label=y_train),
nrounds=50,verbose=0)
preds<-predict(model_optimal,newdata=xgb.DMatrix(x_test))
class<-ifelse(preds>0.5,1,0)
acc<-mean(class==y_test)*100
rmse<-sqrt(mean((y_test-preds)^2))
print(paste0("Trees:50|Accuracy:",round(acc,2),"|RMSE:",round(rmse,4)))

#could it because of different tuning methods?
#ill now try cross validation and see if results are the same
#---------------------------------------------------

#training the data
train_matrix<-xgb.DMatrix(x_train,label=y_train)
xgb_params<-list(objective="binary:logistic")

set.seed(10000)

cv_results<-xgb.cv(params=xgb_params,data=train_matrix,nrounds=500,nfold=10,early_stopping_rounds=20,verbose=0)
#CV splits the training data into 10 parts(k folds). It trains on 9 parts and tests on the 1 remaining part, rotating through all 10 parts. 
#This ensures the model isn't just lucky on one specific split.
#model will trains 90% of the model and only validates 10%
#Itll run through 500 trees max and will stop if accuracy doesn't improve after 20 trees


best_trees<-which.min(cv_results$evaluation_log$test_logloss_mean)
print(paste0("BestNumberofTrees:",best_trees))
#cV shows 43 is in fact more optimal than 50

final_model<-xgb.train(params=xgb_params,data=train_matrix,nrounds=best_trees,verbose=0)
test_matrix<-xgb.DMatrix(x_test)
cv_probs<-predict(final_model,test_matrix)

cv_classes<-as.numeric(cv_probs>0.5)
# prediction of the probabilities, like said before prob, prob of>0.5 means expensive otherise cheap

#To further verify if anything else might distort the output ill use AUC which will measure
#how well model separates expensive from cheap from calculating area under the curve.
#AUC= 0.5 means random guessing ,value closer to 1 implies no random guessing and the model is near perfect

print(paste0("Accuracy:",round(mean(cv_classes==y_test)*100,2),"|RMSE:",round(sqrt(mean((y_test-cv_probs)^2)),4),
"|AUC:",round(as.numeric(auc(roc(y_test,cv_probs,quiet=TRUE))),4)))
print(paste0("Trees:50|Accuracy:",round(acc,2),"|RMSE:",round(rmse,4)))

#we can see data is marginal so we can confirm accuracy is at 84.1% with a RMSE of 0.338

#--------------------------------------------------------------------------------------

#neural network
library(nnet)
num_cols <- c("availability_365","calculated_host_listings_count","number_of_reviews","last_review_num","latitude","longitude")
mu <- colMeans(train[, num_cols]); sdv <- apply(train[, num_cols], 2, sd)
train_s <- as.data.frame(train); test_s <- as.data.frame(test)
train_s[, num_cols] <- scale(train[, num_cols], center = mu, scale = sdv)
test_s[, num_cols]  <- scale(test[, num_cols],  center = mu, scale = sdv)
set.seed(10000)
nn_model2 <- nnet(is_expensive ~ ., data = train_s, size = 10, decay = 0.01, maxit = 500, trace = FALSE)
nn_probs2 <- as.numeric(predict(nn_model2, newdata = test_s, type = "raw"))
print(paste0("NeuralNetworkAccuracy:", round(mean((nn_probs2 > 0.5) == y_test) * 100, 2), "%|RMSE:", round(sqrt(mean((y_test - nn_probs2)^2)), 4)))


#compare
#--------------------------------------
#FINALLIST
#--------------------------------------

#1.Getthepredictions
#(Assumingyoualreadyhavepred_probs, cv_probs, and nn_probs saved in your environment)

#2.CalculateAccuracyandRMSEforallmodels
glm_acc<-mean(pred_classes==actual_classes)*100
glm_rmse<-sqrt(mean((actual_classes-pred_probs)^2))

xgb_acc<-mean(cv_classes==y_test)*100
xgb_rmse<-sqrt(mean((y_test-cv_probs)^2))


#3.Printtheleaderboard
print(paste0("1.LogisticGLM|Accuracy:",round(glm_acc,2),"%|RMSE:",round(glm_rmse,4)))
print(paste0("2.XGBoost|Accuracy:",round(xgb_acc,2),"%|RMSE:",round(xgb_rmse,4)))
print(paste0("NeuralNetworkAccuracy:", round(mean((nn_probs2 > 0.5) == y_test) * 100, 2), "%|RMSE:", round(sqrt(mean((y_test - nn_probs2)^2)), 4)))


