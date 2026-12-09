#under R 4.4.2
#research question:
#"Which characteristics are associated with Airbnb listing prices in New York City in 2019?

library(car)
library(readxl)
NYC_BNB <- read_excel("C://Users/jiayu/Downloads/AB_NYC_2019.xlsx")

#if data matches excel sheet and if its loaded in properly
summary(NYC_BNB)
str(NYC_BNB)

#check how many duplicates theyre 
sum(duplicated(NYC_BNB))
#results show zero

#check any missing data
colSums(is.na(NYC_BNB))
#there 22 missing host names but since its the only variable that not a predictor we don't really care.The others are
#predictors and they all show zero meaning no missing data is there and we can proceed with the analysis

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
#however gamma cannot compute vale of zero in the response variable(price)
#we'll only remove zero from price if there is any

#check if price has zero (if they were given a free stay perhaps?or won a voucher?)
sum(NYC_BNB$price==0)
#we see 11 zeros which is quite marginal so removing it wont affect our output as we have 48895 in total.

#Data loading the factors in and invalidating free stays
NYC_BNB$room_type<-factor(NYC_BNB$room_type)
NYC_BNB$neighbourhood_group<-factor(NYC_BNB$neighbourhood_group)
NYC_BNB$last_review_num<-as.numeric(as.Date(NYC_BNB$last_review))
NYC_BNB_pos<-subset(NYC_BNB,price>0)

#fit gamma GLM
model_with_all<-glm(price~neighbourhood_group+room_type+
minimum_nights+availability_365+calculated_host_listings_count+
number_of_reviews+reviews_per_month+last_review_num+latitude+longitude,
family=Gamma(link="log"),data=NYC_BNB_pos)
summary(model_with_all)
#we can see that minimum nights (p=0.687) and review per month (p=0.709) are insignificant as p >0.05 so we drop these 2 predictors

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
#we can see all 8 precitors have significant correlation with the price as p<0.001 tested by likelihood test.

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
barplot(pct,horiz=TRUE,las=1,col="steelblue",xlab="%changeinprice(vsEntireHome)",main="PriceeffectbyRoomType",cex.names=0.9,xaxp=c(-70,10,8))
abline(v=0,lty=2)
# we can see that entire homes are the most expensive type to purchase
#shared rooms are around 65% cheaper and private rooms are roughly 54% cheaper than entire homes.


#now lets explore the continuous predictors e.g longitude,latitude,number of reviews and last reviewed,
#availability and numbers of host listings





