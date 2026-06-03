import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import math

dataset = pd.read_csv(r'C:\Users\shahi\Desktop\Data\Ads_CTR_Optimisation.csv')

N = 10000
d = 10
ads_selected = []
number_of_ads_selected = [0] * d
sum_of_rewards = [0] * d
total_rewards = 0

for n in range(0, N):
    ad = 0
    max_upper_bound = 0
    for i in range(0, d):
        if (number_of_ads_selected[i] > 0):
            average_rewards = sum_of_rewards[i] / number_of_ads_selected[i]
            delta_i = math.sqrt(3/2 * math.log(n + 1) / number_of_ads_selected[i])
            upper_bound = average_rewards + delta_i
        else:
            upper_bound = 1e400

        if upper_bound > max_upper_bound:
            max_upper_bound = upper_bound
            ad = i

    ads_selected.append(ad)
    number_of_ads_selected[ad] += 1
    reward = dataset.values[n, ad]
    sum_of_rewards[ad] += reward
    total_rewards += reward

plt.hist(ads_selected)
plt.title('Histogram of Ads Selected')
plt.xlabel('Ads')
plt.ylabel('Number of times each ad was selected')
plt.show()
