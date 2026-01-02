import pandas as pd

def calculate_features_with_svc(df_hdr, df_svc, group_by_cols, svc_list=None, svc_col='SVC_LVL_DESC'):
    df_svc_grouped = df_svc.groupby(group_by_cols).agg(
        SVC_DISCOUNT=('SVC_DISCOUNT', 'sum'),
        SVC_REVN_DISC_USD=('SVC_REVN_DISC_USD', 'sum'),
        Warr_Attach_Qty=('Warr_Attach_Qty', 'sum'),
        SVC_LIST_PRICE=('SVC_LIST_PRICE', 'sum'),
        CNTRCT_DRTN_WT_QTY = ('CNTRCT_DRTN_WT_QTY', 'sum'),
        ORD_QTY = ('ORD_QTY', 'sum'),
        ATT_QTY = ('ATT_QTY', 'sum'),
        ).reset_index()

    if svc_col in group_by_cols:
        group_by_cols.remove(svc_col)

    df_hdr_grouped = df_hdr.groupby(group_by_cols).agg(
        # SYS_QTY=('SYS_QTY', 'sum')
        HW_LIST_PRICE=('HW_LIST_PRICE', 'sum'),
        TOT_BASE_REVN_DISC_USD=('TOT_BASE_REVN_DISC_USD', 'sum'),
        TOT_SYS_QTY_EXTRNL = ('TOT_SYS_QTY_EXTRNL', 'sum')
    ).reset_index()
            
    # Calculate the additional columns
    df_agg = pd.merge(df_hdr_grouped, df_svc_grouped, on=group_by_cols, how='left')

    df_agg['SRU'] = df_agg['SVC_REVN_DISC_USD'] / df_agg['TOT_SYS_QTY_EXTRNL']
    df_agg['PRU'] = df_agg['TOT_BASE_REVN_DISC_USD'] / df_agg['TOT_SYS_QTY_EXTRNL']
    df_agg['AR'] = df_agg['ATT_QTY'] / df_agg['TOT_SYS_QTY_EXTRNL']
    df_agg['DURATION'] = ((df_agg['CNTRCT_DRTN_WT_QTY']/ df_agg['ORD_QTY']) / 365).apply(lambda x: min(x, 5))
    df_agg['VSP'] = df_agg['SVC_LIST_PRICE'] / df_agg['HW_LIST_PRICE']
    df_agg['Total_Disc'] = ((df_agg['HW_LIST_PRICE']-df_agg['TOT_BASE_REVN_DISC_USD']) + df_agg['SVC_DISCOUNT']) / (df_agg['HW_LIST_PRICE'] + df_agg['SVC_LIST_PRICE'])
    df_agg['HW_Disc'] = (df_agg['HW_LIST_PRICE']-df_agg['TOT_BASE_REVN_DISC_USD']) / (df_agg['HW_LIST_PRICE'])
    df_agg['Svc_Disc'] = (df_agg['SVC_DISCOUNT']) / (df_agg['SVC_LIST_PRICE'])

    if svc_list is not None:
        return df_agg[df_agg[svc_col].isin(svc_list)]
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