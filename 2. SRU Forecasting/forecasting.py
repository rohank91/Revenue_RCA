import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.pylab import rcParams

from statsmodels.tools.sm_exceptions import InterpolationWarning
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.stattools import adfuller, kpss

import warnings
warnings.filterwarnings("ignore")
warnings.simplefilter('ignore', InterpolationWarning)

import scipy.stats as stats

import seaborn as sns
from statsmodels.graphics.tsaplots import plot_acf
# from statsmodels.graphics.tsaplots import plot_pacf

from statsforecast import StatsForecast
from statsforecast.models import AutoARIMA, _TS
# from statsforecast.arima import arima_string
from pmdarima import auto_arima as auto_arima_p

from prophet import Prophet

import os
os.environ['NIXTLA_ID_AS_COL'] = '1'

# from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_percentage_error, root_mean_squared_error, r2_score

import pickle

def get_model_artifacts(df, col_val, col1, col2, target_col, model_dir, model, train, train_pred, test, test_pred
                        , forecast, pred_df, forecast_df, aop_df, model_type='ARIMA'):
    # Calculate bounds and update forecasted DataFrame
    forecasted_with_bounds = calculate_bounds(df[df.col==col_val], forecast, target_col=target_col)
    test_pred_with_bounds = calculate_bounds(df[df.col==col_val], test_pred, target_col=target_col)

    # Get output plots
    get_output_plots1(train, train_pred, test, test_pred_with_bounds, forecasted_with_bounds, col_val, target_col
                        , model_dir, residual=False, show_plots=False, model=model_type)
    # Get output plots with bounds
    get_output_plots2(train, train_pred, test, test_pred_with_bounds, forecasted_with_bounds, col_val, target_col
                        , model_dir, show_plots=False, model=model_type)
    # Get output plots with model result metrics
    model_outputs = model_performance(train, test, train_pred, test_pred, model=model_type)
    get_output_plots3(train, train_pred, test, test_pred_with_bounds, forecasted_with_bounds, col_val, model_outputs
                        , target_col, model_dir, show_plots=False, model=model_type)
    
    pd.DataFrame(model_outputs.items()).to_csv(os.path.join(model_dir, f'{model_type}_model_results.csv'))
    # save_model(model.fitted_[0, 0], col_val, model_dir)
    save_model(model, col_val, model_dir, model_type)

    train_pred['col']=col_val
    test_pred_with_bounds['col']=col_val

    pred_df = pd.concat([pred_df, pd.concat([train_pred, test_pred_with_bounds])])

    forecasted_with_bounds['col'] = col_val
    forecast_df = pd.concat([forecast_df, forecasted_with_bounds])

    if model_type=='Prophet':
        pd.merge(df, pred_df[['ds', 'yhat','yhat-lo-50', 'yhat-hi-50', 'yhat-lo-80', 'yhat-hi-80'
                                    , 'yhat-lo-90', 'yhat-hi-90', 'yhat-lo-95', 'yhat-hi-95', 'lo_hist_vals'
                                    , 'hi_hist_vals', 'col']].rename(columns={'ds': 'Month', 'yhat': f'pred_{target_col}'})
                                    , how='left', on=['Month', 'col']).to_csv(os.path.join(model_dir, f'grouped_data.csv'))
    else:   
        pd.merge(df, pred_df[['ds', 'AutoARIMA','AutoARIMA-lo-50', 'AutoARIMA-hi-50', 'AutoARIMA-lo-80', 'AutoARIMA-hi-80'
                                    , 'AutoARIMA-lo-90', 'AutoARIMA-hi-90', 'AutoARIMA-lo-95', 'AutoARIMA-hi-95', 'lo_hist_vals'
                                    , 'hi_hist_vals', 'col']].rename(columns={'ds': 'Month', 'AutoARIMA': f'pred_{target_col}'})
                                    , how='left', on=['Month', 'col']).to_csv(os.path.join(model_dir, f'grouped_data.csv'))
    forecast_df[col1] = forecast_df.col.str.split('_', n=2, expand=True)[0]
    forecast_df[col2] = forecast_df.col.str.split('_', n=2, expand=True)[1]
    # forecast_df['Region'] = 'North_America'
    forecast_df.reset_index(drop=True).to_csv(os.path.join(model_dir, f'Forecast.csv'))

    df_compare = get_comparison_data(train, train_pred, test, test_pred, forecast, aop_df, col_val, model_dir, target_col, show_plots=False, model=model_type)
    df_compare.reset_index(drop=True).to_csv(os.path.join(model_dir, f'Forecast_comparisons.csv'))

def get_comparison_data(train, train_pred, test, test_pred, forecast, aop_df, col_val, dir, target_col, show_plots=True, model='ARIMA'):
    if model=='ARIMA':
        y = 'AutoARIMA'
    elif model=='Prophet':
        y='yhat'

    df_compare = pd.concat([train_pred[['col', 'ds', y]] , test_pred[['col', 'ds', y]], forecast[['col', 'ds', y]]])
    df_compare = df_compare.merge(pd.concat([train[['ds', 'y']], test[['ds', 'y']]]), on='ds', how='left')
    df_compare = df_compare.merge(aop_df[['ds', f'AOP {target_col}']], on='ds', how='left')
    df_compare = df_compare.rename(columns={y: f'Pred {target_col}', 'y': f'Actual {target_col}'})

    df_plot=df_compare.set_index('ds')

    fig, ax = plt.subplots(1, 1, figsize = (20, 8))

    plt.plot(df_plot[f'Actual {target_col}'], 'k--', linewidth=2 ,label={target_col})
    plt.plot(df_plot[f'Pred {target_col}'], 'b-',  linewidth=2, label=f"{model} Prediction")
    plt.plot(df_plot[f'AOP {target_col}'], 'r-',  linewidth=2, label=f"AOP {target_col}")

    ax.set_title(' Forecast', fontsize=20)
    ax.set_ylabel(f'Monthly {target_col}', fontsize=15)
    ax.set_xlabel('Month', fontsize=15)
    ax.legend(prop={'size': 15})
    ax.grid()

    plt.savefig(os.path.join(dir, f'Forecast_comparison_plots_{col_val}.png'))

    if show_plots:
        plt.show()

    return df_compare

def append_decomposition_components(train, train_pred, test, test_pred, forecast, trend, seasonal
                                    , forecast_horizon, seasonality_mode='additive'):
    test_pred.index = range(len(train_pred), len(train_pred)+len(test_pred))

    # Append Seasonality back to residual / predicted values
    if seasonality_mode=='additive':
        train, test, train_pred, test_pred = add_seasonal_components(seasonal, train, test, train_pred, test_pred
                                                                            #    , forecast
                                                                            )
        forecast = add_seasonal_components(seasonal[-forecast_horizon:], forecast.reset_index(drop=True))[0]
    else:
        train, test, train_pred, test_pred = mult_seasonal_components(seasonal, train, test, train_pred, test_pred
                                                                            #    , forecast
                                                                            )
        forecast = mult_seasonal_components(seasonal[-forecast_horizon:], forecast.reset_index(drop=True))[0]

    # Calculate extrapolated trend for future values
    poly = create_extraploation_func(trend)
    extrapolated_trend = poly(np.arange(len(trend) + forecast_horizon))

    # Append Trend back to residual / predicted values
    if seasonality_mode=='additive':
        train, test, train_pred, test_pred= add_trend_components(trend, train, test, train_pred, test_pred)
        forecast= add_trend(forecast, pd.DataFrame(extrapolated_trend[-len(forecast):], columns=['trend']).trend)
    else:
        train, test, train_pred, test_pred= mult_trend_components(trend, train, test, train_pred, test_pred)
        forecast= mult_trend(forecast, pd.DataFrame(extrapolated_trend[-len(forecast):], columns=['trend']).trend)
    
    return train, train_pred, test, test_pred, forecast

def build_model(col_val, model_dir, train, test, season_length, seasonality_mode='additive', freq='MS', forecast_horizon=12, pred_intervals=[50, 80, 90, 95]
                , model_type='ARIMA', pmdarima=True, hyper_paras=None, trend_flg='flat'):
        
        if seasonality_mode=='multiplicative':
            # print(train, test)
            train.y = np.log(train.y)
            test.y = np.log(test.y)
            # train.y = np.log1p(train.y)
            # test.y = np.log1p(test.y)
            # print(train,test)
        
        if model_type=='Prophet':
            model, test_pred, forecast = build_prophet_model(train, test, season_length, freq, trend_flg, seasonality_mode,
                                                                forecast_horizon, pred_intervals
                                                                    , hyper_paras=hyper_paras
                                                                    )
            
            res_paras, residual, train_pred = get_residuals_prophet(model, train, col_val, model_dir, show_plots=False)
        elif model_type=='ARIMA':
            try:
                model, test_pred, forecast = build_sf_arima_model(train, test, season_length, freq, forecast_horizon,
                                                                               pred_intervals
                                                                                # , pointwise=True
                                                                                , pmdarima=pmdarima
                                                                                #   ,D=0
                                                                                , hyper_paras=hyper_paras
                                                                                )
            except:
                model, test_pred, forecast = build_sf_arima_model(train, test, season_length, freq, forecast_horizon,
                                                                               pred_intervals
                                                                                # , pointwise=True
                                                                                , pmdarima=pmdarima
                                                                              ,D=0
                                                                              , hyper_paras=hyper_paras
                                                                               )
            res_paras, residual, train_pred = get_residuals_pmd(model, train, col_val, model_dir, show_plots=False)

        if seasonality_mode=='multiplicative':
            train.y = np.exp(train.y)
            test.y = np.exp(test.y)
            if model_type=='ARIMA':
                train_pred.AutoARIMA = np.exp(train_pred.AutoARIMA)
                test_pred.loc[:, test_pred.columns.str.contains('AutoARIMA')] = test_pred.loc[:, test_pred.columns.str.contains('AutoARIMA')].apply(lambda x: np.exp(x))
                forecast.loc[:, forecast.columns.str.contains('AutoARIMA')] = forecast.loc[:, forecast.columns.str.contains('AutoARIMA')].apply(lambda x: np.exp(x))
            elif model_type=='Prophet':
                train_pred.yhat = np.exp(train_pred.yhat)
                test_pred.loc[:, test_pred.columns.str.contains('yhat')] = test_pred.loc[:, test_pred.columns.str.contains('yhat')].apply(lambda x: np.exp(x))
                forecast.loc[:, forecast.columns.str.contains('yhat')] = forecast.loc[:, forecast.columns.str.contains('yhat')].apply(lambda x: np.exp(x))
            
            # train.y = np.expm1(train.y)
            # test.y = np.expm1(test.y)
            # if model_type=='ARIMA':
            #     train_pred.AutoARIMA = np.expm1(train_pred.AutoARIMA)
            #     test_pred.loc[:, test_pred.columns.str.contains('AutoARIMA')] = test_pred.loc[:, test_pred.columns.str.contains('AutoARIMA')].apply(lambda x: np.expm1(x))
            #     forecast.loc[:, forecast.columns.str.contains('AutoARIMA')] = forecast.loc[:, forecast.columns.str.contains('AutoARIMA')].apply(lambda x: np.expm1(x))
            # elif model_type=='Prophet':
            #     train_pred.yhat = np.expm1(train_pred.yhat)
            #     test_pred.loc[:, test_pred.columns.str.contains('yhat')] = test_pred.loc[:, test_pred.columns.str.contains('yhat')].apply(lambda x: np.expm1(x))
            #     forecast.loc[:, forecast.columns.str.contains('yhat')] = forecast.loc[:, forecast.columns.str.contains('yhat')].apply(lambda x: np.expm1(x))
        return model, train_pred, test_pred, forecast, residual, res_paras

def get_decomposition_results(season_length, seasonality_mode, model_dir, df, col_val, target_col, date_col, freq):
        try:
            trend, seasonal, res = get_decomp_plots(df, col_val, target_col=target_col, dir=model_dir
                                                    , season_length=season_length, model=seasonality_mode, show_plots=False)
        except:
            # If missing dates for getting decomposition components, add data for the same using linear interpolation
            df[date_col] = pd.to_datetime(df[date_col])
            full_date_range = pd.date_range(start=df[date_col].min(), end=df[date_col].max(), freq=freq)
            df.set_index(date_col, inplace=True)
            df = df.reindex(full_date_range)
            df[target_col] = df[target_col].interpolate(method='linear')
            df.reset_index(inplace=True)
            df.rename(columns={'index': date_col}, inplace=True)
            trend, seasonal, res = get_decomp_plots(df, col_val, target_col=target_col, dir=model_dir
                                                    , season_length=season_length, model=seasonality_mode, show_plots=False)

        return trend, seasonal, res

def calculate_aop_features_with_svc(df, group_by_cols
                                    # , svc_list=None, svc_col='SVC_LVL_DESC'
                                    ):
    # if svc_col in group_by_cols:
    #     group_by_cols.remove(svc_col)
    # df_agg = df.groupby(group_by_cols + [svc_col]).agg(
    #     TOT_BASE_REVN_DISC_USD_FCST=('TOT_BASE_REVN_DISC_USD_FCST', 'sum'),
    #     SVC_REVN_DISC_USD_FCST=('SVC_REVN_DISC_USD_FCST', 'sum'),
    #     TOT_SYS_QTY_EXTRNL_FCST = ('TOT_SYS_QTY_EXTRNL_FCST', 'sum')
    # ).reset_index()
    df_agg = df.groupby(group_by_cols).agg(
        TOT_BASE_REVN_DISC_USD_FCST=('TOT_BASE_REVN_DISC_USD_FCST', 'sum'),
        SVC_REVN_DISC_USD_FCST=('SVC_REVN_DISC_USD_FCST', 'sum'),
        TOT_SYS_QTY_EXTRNL_FCST = ('TOT_SYS_QTY_EXTRNL_FCST', 'sum')
    ).reset_index()

    df_agg['AOP SRU'] = df_agg['SVC_REVN_DISC_USD_FCST'] / df_agg['TOT_SYS_QTY_EXTRNL_FCST']

    # if svc_list is not None:
    #     return df_agg[df_agg[svc_col].isin(svc_list)]
    return df_agg

def get_aop_data(df, col_val
                #  , offr_col
                 , group_by_cols):
    # if col2==offr_col:
    #     df_aop = calculate_aop_features_with_svc(df[
    #     (df[col1]==col_val.split('_')[0])]
    #     , group_by_cols
    #     , svc_list = [col_val.split('_')[1]]
    #     , svc_col=offr_col
    #     )
    # elif col1==offr_col:
    #     df_aop = calculate_aop_features_with_svc(df[
    #     (df[col2]==col_val.split('_')[1])]
    #     , group_by_cols
    #     , svc_list = [col_val.split('_')[0]]
    #     , svc_col=offr_col
    #     )
    # else:
    df_aop = calculate_aop_features_with_svc(df[df['col']==col_val]
        , group_by_cols
        )
    # df_grp = df_grp[df_grp.SVC_LVL_DESC==col_val.split('_')[1]]
    df_aop['ds'] = df_aop['FISCAL_MONTH'].apply(change_date)
    return df_aop

def write_results_to_file(results, filename):
    with open(filename, 'w') as file:
        file.write(results)

def stationarity_check(TS):
    
    # Calculate rolling statistics
    # rolmean = TS.rolling(window = 8, center = False).mean()
    # rolstd = TS.rolling(window = 8, center = False).std()
    
    # Perform the Dickey Fuller Test
    adf_result = adfuller(TS)

    # Perform the KPSS Test
    kpss_result = kpss(TS, regression='c', nlags='auto') 
    
    #Plot rolling statistics:
    #fig = plt.figure(figsize=(12,6))
    #orig = plt.plot(TS, color='blue',label='Original')
    #mean = plt.plot(rolmean, color='red', label='Rolling Mean')
    #std = plt.plot(rolstd, color='black', label = 'Rolling Std')
    #plt.legend(loc='best')
    #plt.title('Rolling Mean & Standard Deviation')
    #plt.show(block=False)
    
    # Print Dickey-Fuller test results
    # print ('Results of Dickey-Fuller Test:')

    adf_output = pd.Series(adf_result[0:4], index=['Test Statistic','p-value','#Lags Used','Number of Observations Used'])
    for key,value in adf_result[4].items():
        adf_output['Critical Value (%s)'%key] = value

    kpss_output = pd.Series(kpss_result[0:3], index=['Test Statistic','p-value','#Lags Used'])
    for key,value in kpss_result[3].items():
        kpss_output['Critical Value (%s)'%key] = value

    return adf_output, kpss_output

def get_ar(df, group_by_cols):
    df_svc = df.groupby(group_by_cols ).agg(
        # HW_LIST_PRICE=('HW_LIST_PRICE', 'sum'),
        # TOT_BASE_REVN_DISC_USD=('TOT_BASE_REVN_DISC_USD', 'sum'),
        # SVC_DISCOUNT=('SVC_DISCOUNT', 'sum'),
        # SVC_REVN_DISC_USD=('SVC_REVN_DISC_USD', 'sum'),
        Warr_Attach_Qty=('Warr_Attach_Qty', 'sum'),
        # SVC_LIST_PRICE=('SVC_LIST_PRICE', 'sum'),
        # CNTRCT_DRTN_WT_QTY = ('CNTRCT_DRTN_WT_QTY', 'sum'),
        # ORD_QTY = ('ORD_QTY', 'sum')
    ).reset_index()
    # print(df_svc.shape)

    if 'Offer' in group_by_cols:
        group_by_cols.remove('Offer')
    df_hdr = df.groupby(group_by_cols ).agg(
        SYS_QTY=('SYS_QTY', 'sum')
    ).reset_index()
    # print(df_hdr.shape)
        
    # Calculate the additional columns
    df_agg = pd.merge(df_svc, df_hdr, on=group_by_cols, how='left')

    df_agg.loc[:, 'AR'] = df_agg['Warr_Attach_Qty'] / df_agg['SYS_QTY']

    return df_agg

def calculate_features(df, group_by_cols):
    
    df_agg = df.groupby(group_by_cols).agg(
        HW_LIST_PRICE=('HW_LIST_PRICE', 'sum'),
        TOT_BASE_REVN_DISC_USD=('TOT_BASE_REVN_DISC_USD', 'sum'),
        TOT_SYS_QTY_EXTRNL = ('TOT_SYS_QTY_EXTRNL', 'sum'),
        SVC_DISCOUNT=('SVC_DISCOUNT', 'sum'),
        SVC_REVN_DISC_USD=('SVC_REVN_DISC_USD', 'sum'),
        Warr_Attach_Qty=('Warr_Attach_Qty', 'sum'),
        SVC_LIST_PRICE=('SVC_LIST_PRICE', 'sum'),
        CNTRCT_DRTN_WT_QTY = ('CNTRCT_DRTN_WT_QTY', 'sum'),
        ORD_QTY = ('ORD_QTY', 'sum'),
        ATT_QTY = ('ATT_QTY', 'sum'),
        # 
        ).reset_index()
    
    # Calculate the additional columns
    df_agg['SRU'] = df_agg['SVC_REVN_DISC_USD'] / df_agg['TOT_SYS_QTY_EXTRNL']
    df_agg['PRU'] = df_agg['TOT_BASE_REVN_DISC_USD'] / df_agg['TOT_SYS_QTY_EXTRNL']
    df_agg['AR'] = df_agg['ATT_QTY'] / df_agg['TOT_SYS_QTY_EXTRNL']
    df_agg['DURATION'] = ((df_agg['CNTRCT_DRTN_WT_QTY']/ df_agg['ORD_QTY']) / 365).apply(lambda x: min(x, 5))
    df_agg['VSP'] = df_agg['SVC_LIST_PRICE'] / df_agg['HW_LIST_PRICE']
    df_agg['Total_Disc'] = ((df_agg['HW_LIST_PRICE']-df_agg['TOT_BASE_REVN_DISC_USD']) + df_agg['SVC_DISCOUNT']) / (df_agg['HW_LIST_PRICE'] + df_agg['SVC_LIST_PRICE'])
    df_agg['HW_Disc'] = (df_agg['HW_LIST_PRICE']-df_agg['TOT_BASE_REVN_DISC_USD']) / (df_agg['HW_LIST_PRICE'])
    df_agg['Svc_Disc'] = (df_agg['SVC_DISCOUNT']) / (df_agg['SVC_LIST_PRICE'])

    return df_agg

def change_date(x, identifier='M'):
    if identifier=='Q':
        if isinstance(x, str):
            if x.split(identifier)[-1] == '02':
                x_trans = pd.to_datetime('-'.join([x.split(identifier)[0]]+['06', '01']))
            elif x.split(identifier)[-1] == '03':
                x_trans = pd.to_datetime('-'.join([x.split(identifier)[0]]+['09', '01']))
            elif x.split(identifier)[-1] == '04':
                x_trans = pd.to_datetime('-'.join([x.split(identifier)[0]]+['12', '01']))
            else:
                x_trans = pd.to_datetime('-'.join([x.split(identifier)[0]]+['03', '01']))
        else:
            if str(x).split(identifier)[-1] == '02':
                x_trans = pd.to_datetime('-'.join([str(x).split(identifier)[0]]+['06', '01']))
            elif str(x).split(identifier)[-1] == '03':
                x_trans = pd.to_datetime('-'.join([str(x).split(identifier)[0]]+['09', '01']))
            elif str(x).split(identifier)[-1] == '04':
                x_trans = pd.to_datetime('-'.join([str(x).split(identifier)[0]]+['12', '01']))
            else:
                x_trans = pd.to_datetime('-'.join([str(x).split(identifier)[0]]+['03', '01']))
    else:
        if isinstance(x, str):
            x_trans = pd.to_datetime('-'.join(x.split(identifier)+['01']))
        else:
            x_trans = pd.to_datetime('-'.join(str(x).split(identifier)+['01']))
    return x_trans

def calc_sru(input_df, group_by_cols):
    # print(input_df.shape)
    # print(input_df.groupby(group_by_cols).reset_index().shape)
    df_t = input_df.groupby(group_by_cols).agg({'SVC_REVN_DISC_USD' : 'sum', 
                                             'Warr_Attach_Qty' : 'sum',
                                             }).reset_index()
    # print(df_t.shape)
    df_t['SRU'] = df_t['SVC_REVN_DISC_USD'] / df_t['Warr_Attach_Qty']
    return df_t

# decompose time series
def get_decomp_plots(input_df, col_val, target_col, dir, season_length=None, model='additive', show_plots=True):
   # cols = ['FISCAL_MONTH']
   # df_t = calc_sru(input_df, cols)

   input_df =  input_df.set_index('Month')
#    print(input_df)

   if season_length:
        decomposition = seasonal_decompose(input_df[target_col]
                                            , two_sided=False
                                            ,period = season_length
                                            , extrapolate_trend='freq'
                                            , model=model
                                            )
   else:
        decomposition = seasonal_decompose(input_df[target_col]
                                            , two_sided=False
                                            , extrapolate_trend='freq'
                                            , model=model
                                            )
   trend = decomposition.trend
   seasonal = decomposition.seasonal
   residual = decomposition.resid

   # figure parameters
   rcParams['figure.figsize'] = 12, 6

   plot_data = pd.DataFrame({"month": input_df.index,
                     "y" : input_df[target_col],
                     "trend" : trend,
                     'seasonal' : seasonal,
                        'residual':residual })
   plot_data.plot(x="month", y=["y", "trend", "seasonal", "residual"])

   plt.savefig(os.path.join(dir, f'Decomposition_plot_{col_val}.png'))

   if show_plots: 
    plt.show()

   return trend, seasonal, residual

# Function to calculate bounds
def calculate_bounds(historical_df, forecasted_df, target_col):
    bounds = []

    for index, row in forecasted_df.iterrows():
        month = row['ds'].month
        year = row['ds'].year

        # Get historical values for the same month in the last two years
        historical_values = historical_df[
            (historical_df['Month'].dt.month == month) &
            (historical_df['Month'].dt.year.isin([year - 1, year - 2]))
        ][target_col]
        # print(historical_values)

        if not historical_values.empty:
            # Calculate mean and standard deviation
            mean_value = historical_values.mean()
            std_dev = historical_values.std()

            # Define bounds (you can adjust the multiplier as needed)
            lower_bound = mean_value - 1.5 * std_dev  # Lower bound
            upper_bound = mean_value + 1.5 * std_dev  # Upper bound

            bounds.append((lower_bound, upper_bound))
        else:
            # If no historical data is available, set default bounds
            bounds.append((None, None))

    # print(bounds)
    # # Add bounds to forecasted DataFrame
    forecasted_df['lo_hist_vals'] = [b[0] for b in bounds]
    forecasted_df['hi_hist_vals'] = [b[1] for b in bounds]

    return forecasted_df

class PMDAutoARIMA(_TS):
    
    def __init__(self, season_length: int, D, freq, hyper_paras: None):
        self.season_length = season_length
        self.D = D
        self.freq= freq
        self.hyper_paras = hyper_paras
        # self.model = None  # To store the fitted model

    def fit(self, y, X=None):
        if self.hyper_paras is None:
            model = auto_arima_p(
                y, m=self.season_length,
                D=self.D,
                random_state=42
                # ,trace = True 
                ,error_action ='ignore',   # we don't want to know if an order does not work 
                suppress_warnings = True
                # with_intercept=False #ensure comparability with Nixtla's implementation
            ).fit(y)
        else:
            model = auto_arima_p(
                y, m=self.season_length,
                # D=self.D,
                random_state=42
                # ,trace = True 
                ,error_action ='ignore',   # we don't want to know if an order does not work 
                suppress_warnings = True,
                # with_intercept=False #ensure comparability with Nixtla's implementation
                **self.hyper_paras
            ).fit(y)
        return model
    
    def forecast(self, y, h, X=None, X_future=None, fitted=False
                #  , level=None
                 ):
        # if self.model is None:
        #     raise ValueError("The model must be fitted before forecasting.")
        model = auto_arima_p(
            y, m=self.season_length,
            D=self.D,
            random_state=42
            # ,trace = True
            , 
            error_action ='warn',   # we don't want to know if an order does not work 
            suppress_warnings = True,
            # with_intercept=False #ensure comparability with Nixtla's implementation
        )
        
        return {'mean': model.predict(n_periods=h)}
    
    def __repr__(self):
        return 'AutoARIMA'

def build_sf_arima_model(train, test, season_length=12, freq='MS', forecast_horizon=12, pred_intervals=None, pointwise=False
                         , pmdarima=False, D=None, hyper_paras=None):
    if pmdarima:
        # if hyper_paras is not None:
        #     models = [PMDAutoARIMA(season_length=season_length, D=D, freq=freq, hyper_paras=hyper_paras)]
        # else:
        #     models = [PMDAutoARIMA(season_length=season_length, D=D, freq=freq)]
        models = [PMDAutoARIMA(season_length=season_length, D=D, freq=freq, hyper_paras=hyper_paras)]
        sf_model = StatsForecast(
                df=train,
                models=models,
                freq=freq, 
                n_jobs=-1
                )

    else:
        if hyper_paras is not None:
            models = [AutoARIMA(season_length=season_length
                                # ,trace = True, 
                            #   error_action ='ignore',   # we don't want to know if an order does not work 
                            #   suppress_warnings = True,
                                # , stepwise=False
                                # ,random_state=42
                                ,**hyper_paras)]
        else:
            models = [AutoARIMA(season_length=season_length
                                # ,trace = True, 
                            #   error_action ='ignore',   # we don't want to know if an order does not work 
                            #   suppress_warnings = True,
                                # , stepwise=False
                                # ,random_state=42
                                )]
        sf_model = StatsForecast(models=models,
                   freq=freq, 
                   n_jobs=-1)
        # fit_model = sf_model.fit(train)
    # print(sf_model)
    sf_model.fit(train)

    if not pointwise:

        if not pmdarima:
            forecast = sf_model.predict(h=len(test)+forecast_horizon, level=pred_intervals)
        else:
            # Fit the PMDAutoARIMA model

            forecast = sf_model.forecast(df=train, h=len(test) + forecast_horizon)

            # Add confidence intervals if needed
            if pred_intervals is not None:
                for level in pred_intervals:
                    # print(len(test) + forecast_horizon)
                    conf_int = sf_model.fitted_[0,0].predict(len(test) + forecast_horizon, return_conf_int=True, alpha=1 - level/100)[1]
                    
                    forecast[f'AutoARIMA-lo-{level}'] = conf_int[:, 0]
                    forecast[f'AutoARIMA-hi-{level}'] = conf_int[:, 1]

    else:
        pred_df = train.copy()
        forecast = pd.DataFrame()
        for i in range(len(test)+forecast_horizon):
            if not pmdarima:
                pt_pred = sf_model.forecast(df=pred_df[i:], h=1,
                                    fitted=True, 
                                    level=pred_intervals)
            else:
                pt_pred = sf_model.forecast(df=pred_df[i:], h=1
                                            ,
                    # fitted=True, 
                    # level=pred_intervals
                    )
                if pred_intervals is not None:
                    for level in pred_intervals:
                        conf_int = sf_model.fitted_[0,0].predict(1, return_conf_int=True, alpha=1 - level/100)[1]
     
                        pt_pred[f'AutoARIMA-lo-{level}'] = conf_int[:, 0]
                        pt_pred[f'AutoARIMA-hi-{level}'] = conf_int[:, 1]

            # print(pt_pred)
            # forecast = pd.concat([forecast, pt_pred.rename(columns={'AutoARIMA': 'y'})[['ds', 'y', 'unique_id']]], ignore_index=True)
            # pred_df = pd.concat([pred_df, pt_pred], ignore_index=True)
            pred_df = pd.concat([pred_df, pt_pred.rename(columns={'AutoARIMA': 'y'})[['ds', 'y', 'unique_id']]])
            # print(pred_df[i:])
            # sf_model.fit(pred_df[i:])

            forecast = forecast._append(pt_pred, ignore_index=True)
            
    # test_pred = forecast.loc[:len(test)-1][[
    #                                         'unique_id', 
    #                                         'ds', 'AutoARIMA']]
    test_pred = forecast.loc[:len(test)-1]
    
    forecast = forecast.loc[len(test):]
    # print(forecast)
    
    return sf_model, test_pred, forecast

def add_seasonality(param_grid, model, name=None,period=None,order=None):
    order = param_grid.get(order, 0)
    if order > 0:
        model.add_seasonality(name=name, period=period, fourier_order=order)

def build_prophet_model(train, test, season_length=12, freq='MS', trend_flg='flat', seasonality_mode='additive', forecast_horizon=12
                        , pred_intervals=None, hyper_paras=None):
    model = Prophet(growth = trend_flg, seasonality_mode=seasonality_mode)
    # if hyper_paras is not None:
        # models = [PMDAutoARIMA(season_length=season_length, D=D, freq=freq, hyper_paras=hyper_paras)]
        
    # else:
        # model = Prophet(growth = trend_flg, seasonality_mode=seasonality_mode)

    model.weekly_seasonality = False
    model.monthly_seasonality = False
    model.yearly_seasonality = False

    if season_length==12:
        add_seasonality(hyper_paras, model, name="yearly", period=365.25,order="yearly_order")
    elif season_length==3:
        add_seasonality(hyper_paras, model, name="quarterly", period=90,order="quarterly_order")

    model.fit(train)

    # if not pmdarima:
    future = model.make_future_dataframe(periods=len(test)+forecast_horizon, freq=freq)
    # print(future)
    forecast = model.predict(future).rename(columns={'yhat_lower':'yhat-lo-80', 'yhat_upper':'yhat-hi-80'})
    # else:
    #     # Fit the PMDAutoARIMA model

    #     forecast = sf_model.forecast(df=train, h=len(test) + forecast_horizon)

    # Add confidence intervals if needed
    if pred_intervals is not None:
        for level in pred_intervals:
            if level==80:
                continue
            # print(len(test) + forecast_horizon)
            conf_int = Prophet(growth = trend_flg, seasonality_mode=seasonality_mode, interval_width=level/100).fit(train).predict(future)[['yhat_upper', 'yhat_lower']]
            
            forecast[f'yhat-lo-{level}'] = conf_int.yhat_lower
            forecast[f'yhat-hi-{level}'] = conf_int.yhat_upper
            
    # test_pred = forecast.loc[:len(test)-1][[
    #                                         'unique_id', 
    #                                         'ds', 'AutoARIMA']]
    forecast['unique_id'] = 1

    test_pred = forecast.loc[len(train):len(train)+len(test)-1]
    
    forecast = forecast.loc[len(train)+len(test):]
    # print(forecast)
    
    return model, test_pred, forecast

def get_residuals_sf(sf, train, col_val, show_plots=True):
    result=sf.fitted_[0,0].model_

    residual=pd.DataFrame(result.get("residuals"), columns=["residual Model"])

    train_pred = train[['unique_id', 'ds']].copy()
    train_pred['AutoARIMA'] = train['y'] - residual['residual Model']

    if show_plots:
        fig, axs = plt.subplots(nrows=2, ncols=2)

        # plot[1,1]
        residual.plot(ax=axs[0,0])
        axs[0,0].set_title("Residuals")

        # plot
        sns.histplot(residual, ax=axs[0,1], kde=True)
        axs[0,1].set_title("Density plot - Residual")

        # plot
        stats.probplot(residual["residual Model"], dist="norm", plot=axs[1,0])
        axs[1,0].set_title('Plot Q-Q')

        # plot
        plot_acf(residual,  lags=len(train)-1, ax=axs[1,1],color="fuchsia")
        axs[1,1].set_title("Autocorrelation")

        plt.savefig(f'Residual_plots_{col_val}.png')

        plt.show()

    return result['arma'], residual, train_pred

def get_residuals_pmd(sf, train, col_val, dir, show_plots=True):
    # result=sf.fitted_[0,0].model_

    # residual=pd.DataFrame(result.get("residuals"), columns=["residual Model"])

    train_pred = train[['unique_id', 'ds']].copy()
    # train_pred['AutoARIMA'] = train['y'] - residual['residual Model']
    train_pred['AutoARIMA'] = sf.fitted_[0, 0].predict_in_sample()

    residual=pd.DataFrame(columns=["residual Model"])
    residual['residual Model'] = train_pred['AutoARIMA'] - train['y']

    fig, axs = plt.subplots(nrows=2, ncols=2)

    # plot[1,1]
    residual.plot(ax=axs[0,0])
    axs[0,0].set_title("Residuals")

    # plot
    sns.histplot(residual, ax=axs[0,1], kde=True)
    axs[0,1].set_title("Density plot - Residual")

    # plot
    stats.probplot(residual["residual Model"], dist="norm", plot=axs[1,0])
    axs[1,0].set_title('Plot Q-Q')

    # plot
    plot_acf(residual,  lags=len(train)-1, ax=axs[1,1],color="fuchsia")
    axs[1,1].set_title("Autocorrelation")

    plt.savefig(os.path.join(dir, f'Residual_plots_{col_val}.png'))

    if show_plots:
        plt.show()

    return sf.fitted_[0, 0].get_params(), residual, train_pred

def get_residuals_prophet(m, train, col_val, dir, show_plots=True):
    # result=sf.fitted_[0,0].model_

    # residual=pd.DataFrame(result.get("residuals"), columns=["residual Model"])

    train_pred = train[['unique_id', 'ds']].copy()
    # train_pred['AutoARIMA'] = train['y'] - residual['residual Model']
    train_pred['yhat'] = m.predict(train).yhat

    residual=pd.DataFrame(columns=["residual Model"])
    residual['residual Model'] = train_pred['yhat'] - train['y']

    fig, axs = plt.subplots(nrows=2, ncols=2)

    # plot[1,1]
    residual.plot(ax=axs[0,0])
    axs[0,0].set_title("Residuals")

    # plot
    sns.histplot(residual, ax=axs[0,1], kde=True)
    axs[0,1].set_title("Density plot - Residual")

    # plot
    stats.probplot(residual["residual Model"], dist="norm", plot=axs[1,0])
    axs[1,0].set_title('Plot Q-Q')

    # plot
    plot_acf(residual,  lags=len(train)-1, ax=axs[1,1],color="fuchsia")
    axs[1,1].set_title("Autocorrelation")

    plt.savefig(os.path.join(dir, f'Residual_plots_{col_val}.png'))

    if show_plots:
        plt.show()

    param_output = {}
    if m.seasonalities.get('weekly') is not None:
        param_output['weekly_order'] = m.seasonalities.get('weekly')['fourier_order']
    if m.seasonalities.get('monthly') is not None:
        param_output['monthly_order'] = m.seasonalities.get('monthly')['fourier_order']
    if m.seasonalities.get('quarterly') is not None:
        param_output['quarterly_order'] = m.seasonalities.get('quarterly')['fourier_order']
    if m.seasonalities.get('yearly') is not None:
        param_output['yearly_order'] = m.seasonalities.get('yearly')['fourier_order']

    return param_output, residual, train_pred

def get_output_plots1(train, train_pred, test, test_pred, forecast, col_val, target_col, dir, residual=False, show_plots=True, model='ARIMA'):
    if model=='ARIMA':
        y='AutoARIMA'
    elif model=='Prophet':
        y='yhat'
    
    # train['AutoARIMA'] = train['y'] - residual['residual Model']
    train[y] = train_pred[y]
    
    test['unique_id'] = test['unique_id'].astype(int)
    test = test.merge(test_pred, how='left', on=['unique_id', 'ds'])

    # plot_df = pd.concat([train, test, forecast]).set_index('ds')
    # plot_df[['y', 'AutoARIMA']].plot(ax=ax, linewidth=2)
    df_plot=pd.concat([train, test, forecast]).set_index('ds')

    fig, ax = plt.subplots(1, 1, figsize = (20, 8))

    plt.plot(df_plot['y'], 'k--', linewidth=2 ,label="y")
    plt.plot(df_plot[y], 'b-',  linewidth=2, label=y)

    ax.set_title(' Forecast', fontsize=20)
    ax.set_ylabel(f'Monthly {target_col}', fontsize=15)
    ax.set_xlabel('Month', fontsize=15)
    ax.legend(prop={'size': 15})
    ax.grid()

    if residual:
        plt.savefig(os.path.join(dir, f'Residual_Output_plots_{col_val}.png'))
    else:
        plt.savefig(os.path.join(dir, f'Output_plots_{col_val}.png'))

    if show_plots:
        plt.show()

def get_output_plots2(train, train_pred, test, test_pred, forecast, col_val, target_col, dir, show_plots=True, model='ARIMA'):
    if model=='ARIMA':
        y='AutoARIMA'
    elif model=='Prophet':
        y='yhat'

    # train['AutoARIMA'] = train['y'] - residual['residual Model']
    train[y] = train_pred[y]
    
    test['unique_id'] = test['unique_id'].astype(int)
    test = test.merge(test_pred, how='left', on=['unique_id', 'ds'])

    # plot_df = pd.concat([train, test, forecast]).set_index('ds')
    # plot_df[['y', 'AutoARIMA']].plot(ax=ax, linewidth=2)
    df_plot=pd.concat([train, test, forecast]).set_index('ds')

    fig, ax = plt.subplots(1, 1, figsize = (20, 8))

    plt.plot(df_plot['y'], 'k--', linewidth=2 ,label="y")
    plt.plot(df_plot[y], 'b-',  linewidth=2, label=y)

    # Specify graph features:
    ax.fill_between(df_plot.index, 
                    df_plot[f'{y}-lo-50'], 
                    df_plot[f'{y}-hi-50'],
                    alpha=.20,
                    # color='lime',
                    label='conf_level_50')
    # ax.fill_between(df_plot.index, 
    #                 df_plot['AutoARIMA-lo-60'], 
    #                 df_plot['AutoARIMA-hi-60'],
    #                 alpha=.20,
    #                 # color='red',
    #                 label='AutoARIMA_level_60')
    # ax.fill_between(df_plot.index, 
    #                 df_plot['AutoARIMA-lo-70'], 
    #                 df_plot['AutoARIMA-hi-70'],
    #                 alpha=.2,
    #                 # color='red',
    #                 label='AutoARIMA_level_70')
    ax.fill_between(df_plot.index, 
                    df_plot[f'{y}-lo-80'], 
                    df_plot[f'{y}-hi-80'],
                    alpha=.20,
                    # color='lime',
                    label='conf_level_80')
    ax.fill_between(df_plot.index, 
                    df_plot[f'{y}-lo-90'], 
                    df_plot[f'{y}-hi-90'],
                    alpha=.20,
                    # color='lime',
                    label='conf_level_90')
    ax.fill_between(df_plot.index, 
                    df_plot[f'{y}-lo-95'], 
                    df_plot[f'{y}-hi-95'],
                    alpha=.2,
                    # color='red',
                    label='conf_level_95')
    ax.fill_between(df_plot.index, 
                    df_plot['lo_hist_vals'], 
                    df_plot['hi_hist_vals'],
                    alpha=.20,
                    # color='lime',
                    label='historical_data')

    ax.set_title(' Forecast', fontsize=20)
    ax.set_ylabel(f'Monthly {target_col}', fontsize=15)
    ax.set_xlabel('Month', fontsize=15)
    ax.legend(prop={'size': 15})
    ax.grid()

    plt.savefig(os.path.join(dir, f'Output_plots_with_bounds_{col_val}.png'))

    if show_plots:
        plt.show()

def get_output_plots3(train, train_pred, test, test_pred, forecast, col_val, model_outputs, target_col, dir, show_plots=True, model='ARIMA'):
    if model=='ARIMA':
        y='AutoARIMA'
    elif model=='Prophet':
        y='yhat'

    # train['AutoARIMA'] = train['y'] - residual['residual Model']
    train[y] = train_pred[y]
    
    test['unique_id'] = test['unique_id'].astype(int)
    test = test.merge(test_pred, how='left', on=['unique_id', 'ds'])

    # plot_df = pd.concat([train, test, forecast]).set_index('ds')
    # plot_df[['y', 'AutoARIMA']].plot(ax=ax, linewidth=2)
    df_plot=pd.concat([train, test, forecast]).set_index('ds')

    fig, ax = plt.subplots(1, 1, figsize = (20, 8))

    plt.plot(df_plot['y'], 'k--', linewidth=2 ,label="y")
    plt.plot(df_plot[y], 'b-',  linewidth=2, label=y)

    # Specify graph features:
    ax.fill_between(df_plot.index, 
                    df_plot[f'{y}-lo-50'], 
                    df_plot[f'{y}-hi-50'],
                    alpha=.20,
                    # color='lime',
                    label='conf_level_50')
    # ax.fill_between(df_plot.index, 
    #                 df_plot['AutoARIMA-lo-60'], 
    #                 df_plot['AutoARIMA-hi-60'],
    #                 alpha=.20,
    #                 # color='red',
    #                 label='AutoARIMA_level_60')
    # ax.fill_between(df_plot.index, 
    #                 df_plot['AutoARIMA-lo-70'], 
    #                 df_plot['AutoARIMA-hi-70'],
    #                 alpha=.2,
    #                 # color='red',
    #                 label='AutoARIMA_level_70')
    ax.fill_between(df_plot.index, 
                    df_plot[f'{y}-lo-80'], 
                    df_plot[f'{y}-hi-80'],
                    alpha=.20,
                    # color='lime',
                    label='conf_level_80')
    ax.fill_between(df_plot.index, 
                    df_plot[f'{y}-lo-90'], 
                    df_plot[f'{y}-hi-90'],
                    alpha=.20,
                    # color='lime',
                    label='conf_level_90')
    ax.fill_between(df_plot.index, 
                    df_plot[f'{y}-lo-95'], 
                    df_plot[f'{y}-hi-95'],
                    alpha=.2,
                    # color='red',
                    label='conf_level_95')
    ax.fill_between(df_plot.index, 
                    df_plot['lo_hist_vals'], 
                    df_plot['hi_hist_vals'],
                    alpha=.20,
                    # color='lime',
                    label='historical_data')

    ax.set_title(' Forecast', fontsize=20)
    ax.set_ylabel(f'Monthly {target_col}', fontsize=15)
    ax.set_xlabel('Month', fontsize=15)
    ax.legend([model_outputs], loc='upper left', prop={'size': 10})
    ax.grid()

    # plt.legend()

    plt.savefig(os.path.join(dir, f'Output_plots_with_bounds_and_metrics_{col_val}.png'))
    
    if show_plots:
        plt.show()

def model_performance(train, test, train_pred, test_pred, model='ARIMA'):
        if model=='ARIMA':
            y='AutoARIMA'
        elif model=='Prophet':
            y='yhat'

        test_pred = test_pred[y].tolist()
        test_list = test['y'].tolist()

        train_pred = train_pred[y].tolist()
        train_list = train['y'].tolist()

        # # Calculate different metrics like MAPE, RMSE, R2
        # fig,ax = plt.subplots(figsize=(15,6))
        test_mape = mean_absolute_percentage_error(test_list, test_pred)
        test_rmse = root_mean_squared_error(test_list, test_pred)
        test_r2 = r2_score(test_list, test_pred)

        train_mape = mean_absolute_percentage_error(train_list, train_pred)
        train_rmse = root_mean_squared_error(train_list, train_pred)
        train_r2 = r2_score(train_list, train_pred)

        return {'Train MAPE' : train_mape,
                'Test MAPE' : test_mape,
                'Train RMSE' : train_rmse,
                'Test RMSE' : test_rmse,
                'Train R2 score' : train_r2,
                'Test R2 score' : test_r2
                }

def add_seasonal(df, seasonal):
    edit_cols = df.loc[:, ~df.columns.isin(['unique_id', 'ds'])].columns
    for col in edit_cols:
        # print(df[col],  seasonal[:len(df)].seasonal)
        # df[col] = df[col] + seasonal.seasonal
        df[col] = df[col] + seasonal
    return df

def mult_seasonal(df, seasonal):
    edit_cols = df.loc[:, ~df.columns.isin(['unique_id', 'ds'])].columns
    for col in edit_cols:
        # print(df[col],  seasonal[:len(df)].seasonal)
        # df[col] = df[col] + seasonal.seasonal
        df[col] = df[col] * seasonal
    return df

def add_seasonal_components(seasonal, *df_list):
    for df in df_list:
        df = add_seasonal(df, seasonal.reset_index(drop=True))
    return df_list

def mult_seasonal_components(seasonal, *df_list):
    for df in df_list:
        df = mult_seasonal(df, seasonal.reset_index(drop=True))
    return df_list

def create_extraploation_func(trend):
    x = np.arange(len(trend))
    y = trend.values

    # Fit a linear model (1st degree polynomial)
    coefficients = np.polyfit(x[~np.isnan(y)], y[~np.isnan(y)], 1)

    # Create a function based on the coefficients to extrapolate the trend
    poly = np.poly1d(coefficients)
    return poly

def add_trend(df, trend):
    edit_cols = df.loc[:, ~df.columns.isin(['unique_id', 'ds'])].columns
    for col in edit_cols:
        # print(df[col],  seasonal[:len(df)].seasonal)
        # df[col] = df[col] + trend.trend             
        df[col] = df[col] + trend
    return df

def mult_trend(df, trend):
    edit_cols = df.loc[:, ~df.columns.isin(['unique_id', 'ds'])].columns
    for col in edit_cols:
        # print(df[col],  seasonal[:len(df)].seasonal)
        # df[col] = df[col] + trend.trend             
        df[col] = df[col] * trend
    return df

def add_trend_components(trend, *df_list):
    for df in df_list:
        df = add_trend(df, trend.reset_index(drop=True))
    return df_list

def mult_trend_components(trend, *df_list):
    for df in df_list:
        df = mult_trend(df, trend.reset_index(drop=True))
    return df_list

def save_model(model, col_val, dir, model_name='ARIMA'):
    with open(os.path.join(dir, f"{model_name}_{col_val}.pkl"), "wb") as f:
        if model_name=='ARIMA':
            pickle.dump(model.fitted_[0, 0], f)
        else:
            pickle.dump(model, f)