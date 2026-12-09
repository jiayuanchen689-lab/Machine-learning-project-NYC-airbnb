#under R 4.4.2
#research question:
#"Which listing, host, location, and review characteristics are associated with Airbnb listing prices in New York City in 2019?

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
#theyre 22 missing host names but since its the only variable that not a predictor we don't really care.The others are
#predictors and they all show zero meaning no missing data is there.

#checking numerical values
num_cols <- sapply(NYC_BNB, is.numeric)
names(NYC_BNB)[num_cols] 
#so neighborhoods ,neighborhood groups,room type and host name are not numerical data

#Check if categorical data contain too many unique types or are not predictors
sapply(NYC_BNB, function(x) length(unique(x)))
#we can see that neighborhood group has 221 unique types,so to prevent over fitting we drop it
#we can see host name is not a predictor so we also drop that too as it provides no valuable output
# we will keep neighborhood group and room type as they only have 5 and 3 unique types respectively

#From the current data given we'll use a gamma function to distribute.however gamma cannot compute zero in the response variable
# and since we're researching the correlation between different predictors to price we'll only remove zero from price

#check if price has zero (if they were given a free stay perhaps?or won voucher?)
sum(NYC_BNB$price==0)
#we see 11 zeros which is quite marginal so removing it wont affect our output as we have 48895 in total.





