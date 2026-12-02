import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from keras.models import Sequential
from keras.layers import LSTM, Dense
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


df = pd.read_excel('finalwithbus.xlsx')
df['DateTime1'] = pd.to_datetime(df['DateTime1'])


df.drop_duplicates(inplace=True)

def preprocess_data(df, freq):
    df_resampled = df.resample(freq, on='DateTime1').mean().dropna()
    scaler = MinMaxScaler()
    scaled_data = scaler.fit_transform(df_resampled[['duration in traffic', 'traffic_flow']])
    return df_resampled, scaled_data, scaler


def prepare_data(scaled_data, time_steps):
    X, y = [], []
    for i in range(time_steps, len(scaled_data)):
        X.append(scaled_data[i-time_steps:i])
        y.append(scaled_data[i, -1]) 
    return np.array(X), np.array(y)


def build_and_train_lstm(X_train, y_train):
    model = Sequential()
    model.add(LSTM(units=48, return_sequences=True, activation='relu', input_shape=(X_train.shape[1], X_train.shape[2])))
    model.add(LSTM(units=48))
    model.add(Dense(units=1, activation='sigmoid'))
    model.compile(optimizer='adam', loss='mean_squared_error')
    model.fit(X_train, y_train, epochs=30, batch_size=12)
    return model


def train_and_predict_lstm(df_resampled, scaled_data, time_steps):
    X, y = prepare_data(scaled_data, time_steps)
    train_size = int(0.8 * len(X))
    X_train, X_test = X[:train_size], X[train_size:]
    y_train, y_test = y[:train_size], y[train_size:]

    model = build_and_train_lstm(X_train, y_train)
    
    train_predictions = model.predict(X_train)
    test_predictions = model.predict(X_test)
    
    
    train_predictions = scaler.inverse_transform(np.concatenate((np.zeros((train_predictions.shape[0], 1)), train_predictions), axis=1))[:, -1]
    test_predictions = scaler.inverse_transform(np.concatenate((np.zeros((test_predictions.shape[0], 1)), test_predictions), axis=1))[:, -1]
    y_train = scaler.inverse_transform(np.concatenate((np.zeros((y_train.shape[0], 1)), y_train.reshape(-1, 1)), axis=1))[:, -1]
    y_test = scaler.inverse_transform(np.concatenate((np.zeros((y_test.shape[0], 1)), y_test.reshape(-1, 1)), axis=1))[:, -1]

    return df_resampled, y_train, train_predictions, y_test, test_predictions


time_steps = 30


df_hourly, scaled_hourly, scaler = preprocess_data(df, 'H')
df_two_hourly, scaled_two_hourly, _ = preprocess_data(df, '2H')
df_three_hourly, scaled_three_hourly, _ = preprocess_data(df, '3H')
df_five_hourly, scaled_five_hourly, _ = preprocess_data(df, '5H')
df_six_hourly, scaled_six_hourly, _ = preprocess_data(df, '6H')


df_hourly, y_train_hourly, train_predictions_hourly, y_test_hourly, test_predictions_hourly = train_and_predict_lstm(df_hourly, scaled_hourly, time_steps)
df_two_hourly, y_train_two_hourly, train_predictions_two_hourly, y_test_two_hourly, test_predictions_two_hourly = train_and_predict_lstm(df_two_hourly, scaled_two_hourly, time_steps)
df_three_hourly, y_train_three_hourly, train_predictions_three_hourly, y_test_three_hourly, test_predictions_three_hourly = train_and_predict_lstm(df_three_hourly, scaled_three_hourly, time_steps)
df_five_hourly, y_train_five_hourly, train_predictions_five_hourly, y_test_five_hourly, test_predictions_five_hourly = train_and_predict_lstm(df_five_hourly, scaled_five_hourly, time_steps)
df_six_hourly, y_train_six_hourly, train_predictions_six_hourly, y_test_six_hourly, test_predictions_six_hourly = train_and_predict_lstm(df_six_hourly, scaled_six_hourly, time_steps)


plt.figure(figsize=(12, 8))
plt.plot(df_hourly.index[-len(y_test_hourly):], y_test_hourly, label='Actual Traffic Flow (Hourly)', color='black')

plt.plot(df_hourly.index[-len(test_predictions_hourly):], test_predictions_hourly, label='Predicted Traffic Flow (Hourly)', linestyle='--', color='green')
plt.plot(df_two_hourly.index[-len(test_predictions_two_hourly):], test_predictions_two_hourly, label='Predicted Traffic Flow (Two-Hourly)', linestyle='--', color='blue')
plt.plot(df_three_hourly.index[-len(test_predictions_three_hourly):], test_predictions_three_hourly, label='Predicted Traffic Flow (Three-Hourly)', linestyle='--', color='purple')
plt.plot(df_five_hourly.index[-len(test_predictions_five_hourly):], test_predictions_five_hourly, label='Predicted Traffic Flow (Five-Hourly)', linestyle='--', color='red')
plt.plot(df_six_hourly.index[-len(test_predictions_six_hourly):], test_predictions_six_hourly, label='Predicted Traffic Flow (Six-Hourly)', linestyle='--', color='orange')

plt.xlabel('DateTime', fontsize=14, fontweight='bold')
plt.ylabel('Traffic Flow', fontsize=14, fontweight='bold')
plt.title('Comparison of Actual Traffic Flow (Hourly) and Predicted Traffic Flow for Different Sampling Rates', fontsize=16)
plt.legend()
plt.grid(True)
plt.show()


mae_hourly = mean_absolute_error(y_test_hourly, test_predictions_hourly)
rmse_hourly = np.sqrt(mean_squared_error(y_test_hourly, test_predictions_hourly))
mse_hourly = mean_squared_error(y_test_hourly, test_predictions_hourly)

mae_two_hourly = mean_absolute_error(y_test_two_hourly, test_predictions_two_hourly)
rmse_two_hourly = np.sqrt(mean_squared_error(y_test_two_hourly, test_predictions_two_hourly))
mse_two_hourly = mean_squared_error(y_test_two_hourly, test_predictions_two_hourly)

mae_three_hourly = mean_absolute_error(y_test_three_hourly, test_predictions_three_hourly)
rmse_three_hourly = np.sqrt(mean_squared_error(y_test_three_hourly, test_predictions_three_hourly))
mse_three_hourly = mean_squared_error(y_test_three_hourly, test_predictions_three_hourly)

mae_five_hourly = mean_absolute_error(y_test_five_hourly, test_predictions_five_hourly)
rmse_five_hourly = np.sqrt(mean_squared_error(y_test_five_hourly, test_predictions_five_hourly))
mse_five_hourly = mean_squared_error(y_test_five_hourly, test_predictions_five_hourly)

mae_six_hourly = mean_absolute_error(y_test_six_hourly, test_predictions_six_hourly)
rmse_six_hourly = np.sqrt(mean_squared_error(y_test_six_hourly, test_predictions_six_hourly))
mse_six_hourly = mean_squared_error(y_test_six_hourly, test_predictions_six_hourly)

print(f'Hourly - MAE: {mae_hourly}, MSE: {mse_hourly}, RMSE: {rmse_hourly}')
print(f'Two-Hourly - MAE: {mae_two_hourly}, MSE: {mse_two_hourly}, RMSE: {rmse_two_hourly}')
print(f'Three-Hourly - MAE: {mae_three_hourly}, MSE: {mse_three_hourly}, RMSE: {rmse_three_hourly}')
print(f'Five-Hourly - MAE: {mae_five_hourly}, MSE: {mse_five_hourly}, RMSE: {rmse_five_hourly}')
print(f'Six-Hourly - MAE: {mae_six_hourly}, MSE: {mse_six_hourly}, RMSE: {rmse_six_hourly}')

errors = {
    'Sampling Rate': ['Hourly', 'Two-Hourly', 'Three-Hourly', 'Five-Hourly', 'Six-Hourly'],
    'MAE': [mae_hourly, mae_two_hourly, mae_three_hourly, mae_five_hourly, mae_six_hourly],
    'MSE': [mse_hourly, mse_two_hourly, mse_three_hourly, mse_five_hourly, mse_six_hourly],
    'RMSE': [rmse_hourly, rmse_two_hourly, rmse_three_hourly, rmse_five_hourly, rmse_six_hourly]
}

errors_df = pd.DataFrame(errors)

fig, ax = plt.subplots(figsize=(12, 8))

errors_df.set_index('Sampling Rate').plot(kind='bar', ax=ax)
plt.title('Error Comparison for Different Sampling Rates', fontsize=16)
plt.ylabel('Error Value', fontsize=14, fontweight='bold')
plt.xlabel('Sampling Rate', fontsize=14, fontweight='bold')
plt.grid(True)
plt.show()