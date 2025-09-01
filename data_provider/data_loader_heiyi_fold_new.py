import numpy as np
import pandas as pd
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import RobustScaler
from datetime import datetime, timedelta
import joblib
import torch

class Dataset_regression():
    '''
    daily 原始特征
        - 数据处理：前值填充，robust
        - 按时间划分，分train，val;且只对train进行截断和标准化
    '''
    def __init__(self, args, data_path='/data/daily_label_research_v1_extend_factors.csv', flag='train',
                 size=None, train_start_year='2010',train_end_year='2018', test_year='2014',val_start_year='2019',ticker_type=0,fold=0):
        if size == None:
            self.seq_len = 0
        else:
            self.seq_len = size[0]
        self.flag = flag
        assert flag in ['train', 'test']
        type_map = {'train': 0, 'test': 1}
        self.set_type = type_map[flag]
        self.train_start_year = train_start_year
        self.train_end_year = train_end_year
        self.val_start_year = val_start_year
        self.test_year = test_year
        self.data_path = data_path
        self.ticker_type = ticker_type
        self.args = args
        self.pred_task = 'y'+str(self.args.pred_task)
        self.fold = fold
        self.__read_data__()

    def train_val_time_split(self):
        start_date = datetime.strptime(str(self.train_start_year + '-01-01'), '%Y-%m-%d')
        end_date = datetime.strptime(str(self.train_end_year + '-12-31'), '%Y-%m-%d')
        total_months = (end_date.year - start_date.year) * 12 + end_date.month - start_date.month + 1
        months_per_fold = total_months // 5
        month_range = []
        current_date = start_date
        for i in range(5):
            if i == 4:  # 最后一折包含剩余的所有月份
                fold_end = end_date
            else:
                fold_end_year = current_date.year + (current_date.month + months_per_fold - 1) // 12
                fold_end_month = (current_date.month + months_per_fold - 1) % 12 + 1
                fold_end = current_date.replace(year=fold_end_year, month=fold_end_month, day=1)
                fold_end += timedelta(days=31)  # 确保包含整个月份
                fold_end = fold_end.replace(day=1) - timedelta(days=1)

            month_range.append((current_date.strftime('%Y-%m-%d'), fold_end.strftime('%Y-%m-%d')))
            current_date = fold_end + timedelta(days=1)
        if self.fold == 0 or self.fold == self.args.num_fold-1:
            return month_range[:self.fold]+month_range[self.fold+1:], month_range[self.fold]
        else:
            return month_range[:self.fold], month_range[self.fold+1:],month_range[self.fold]
    def train_val_test_data_split(self,grouped,cols,train_time,val_time):
        train_set = pd.DataFrame()
        val_set = pd.DataFrame()
        test_set = pd.DataFrame()
        for _, group in grouped:
            # 先做前值填充
            group['ret'] = group['ret'].fillna(0)
            group['volume'] = group['volume'].fillna(0)
            group[cols] = group[cols].ffill()
            # 删除第一行nan
            group.dropna(subset=group.columns[3:], inplace=True, how='any')
            data = group[
                (group['time'] >= str(self.train_start_year + '-01-01')) & (
                            group['time'] <= str(self.train_end_year + '-12-31'))]
            train = group[
                (group['time'] >= train_time[0][0]) & (
                            group['time'] <= train_time[-1][-1])]
            val = group[
                (group['time'] >= val_time[0]) & (
                            group['time'] <= val_time[-1])]
            test = group[
                (group['time'] >= str(self.test_year + '-01-01')) & (group['time'] <= str(self.test_year + '-12-31'))]
            test = pd.concat([data.iloc[-(self.seq_len-1):],test])
            if self.fold == 0:
                train = train.iloc[:-self.args.pred_task]
                train = pd.concat([val.iloc[-(self.seq_len-1):],train])
            if self.fold == self.args.num_fold:
                val = val.iloc[:-self.args.pred_task]
                val = pd.concat([train.iloc[-(self.seq_len-1):],val])
            if len(test) >= self.args.pred_task + self.seq_len - 1:
                test_set = pd.concat([test_set, test])
            # 选取当前 ticker 的数据
            if len(train) >= self.args.pred_task + self.seq_len - 1:
                train_set = pd.concat([train_set, train])
            if len(val) >= self.args.pred_task + self.seq_len - 1:
                val_set = pd.concat([val_set, val])
        return train_set, val_set, test_set

    def train_val_test_data_split_middle(self,grouped,cols,train_time_1,train_time_2,val_time):
        train_set_1 = pd.DataFrame()
        train_set_2 = pd.DataFrame()
        val_set = pd.DataFrame()
        test_set = pd.DataFrame()
        for _, group in grouped: 
            # 先做前值填充
            group['ret'] = group['ret'].fillna(0)
            group['volume'] = group['volume'].fillna(0)
            group[cols] = group[cols].ffill()
            # 删除第一行nan
            group.dropna(subset=group.columns[3:], inplace=True, how='any')
            data = group[
                (group['time'] >= str(self.train_start_year + '-01-01')) & (
                        group['time'] <= str(self.train_end_year + '-12-31'))]
            train_1 = group[
                (group['time'] >= train_time_1[0][0]) & (
                        group['time'] <= train_time_1[-1][-1])]
            train_2 = group[
                (group['time'] >= train_time_2[0][0]) & (
                        group['time'] <= train_time_2[-1][-1])]
            val = group[
                (group['time'] >= val_time[0]) & (
                        group['time'] <= val_time[-1])]
            test = group[
                (group['time'] >= str(self.test_year + '-01-01')) & (group['time'] <= str(self.test_year + '-12-31'))]
            test = pd.concat([data.iloc[-(self.seq_len - 1):], test])
            train_2 = train_2.iloc[:-self.args.pred_task]
            train_2 = pd.concat([val.iloc[-(self.seq_len - 1):], train_2])
            val = pd.concat([train_1.iloc[-(self.seq_len - 1):], val])
            if len(test) >= self.args.pred_task + self.seq_len - 1:
                test_set = pd.concat([test_set, test])
            # 选取当前 ticker 的数据
            if len(train_1) >= self.args.pred_task + self.seq_len - 1:
                train_set_1 = pd.concat([train_set_1, train_1])
            if len(train_2) >= self.args.pred_task + self.seq_len - 1:
                train_set_2 = pd.concat([train_set_2, train_2])
            if len(val) >= self.args.pred_task + self.seq_len - 1:
                val_set = pd.concat([val_set, val])
        return train_set_1,train_set_2, val_set, test_set

    def __get_data__(self):
        df = pd.read_feather(self.data_path)

        df = df.iloc[:, :15] 
        df = df.replace([-np.inf, np.inf], np.nan)
        columns = ['time','ticker','y10','main_ret_slp', 'ret', 'close_adj', 'high_adj', 'low_adj', 'open_adj',
             'tr', 'volume', 'capvol0']
        feature_cols = ['main_ret_slp','ret', 'close_adj', 'high_adj', 'low_adj', 'open_adj', 'tr', 'volume', 'capvol0']
        df = df[columns]

        if self.data_path == '/data/stock_daily_2005_2021.feather':
            df['ret'] = df.pop('ret')

        df['time'] = pd.to_datetime(df['time'].astype(str), format='%Y%m%d')
        # 将数据按照时间划分为训练集和测试集
        cols = ['close_adj', 'high_adj', 'low_adj', 'open_adj', 'tr', 'capvol0']

        grouped = df.groupby('ticker')

        if self.fold ==0 or self.fold ==self.args.num_fold-1:
            train_time,val_time = self.train_val_time_split()
            train_set,val_set,test_set = self.train_val_test_data_split(grouped,cols,train_time,val_time)
            scaler = RobustScaler(quantile_range=(5, 95))
            quantiles = train_set[feature_cols].quantile([0.05, 0.95])
            quantiles = quantiles.transpose()
            quantiles.columns = ['q5', 'q95']
            for col in feature_cols:
                train_set[col] = np.clip(train_set[col], quantiles.loc[col, 'q5'], quantiles.loc[col, 'q95'])
                # val_set[col] = np.clip(val_set[col], quantiles.loc[col, 'q5'], quantiles.loc[col, 'q95'])
            # for col in feature_cols[1:]:
            #     test_set[col] = np.clip(test_set[col], quantiles.loc[col, 'q5'], quantiles.loc[col, 'q95'])
            train_set[feature_cols] = scaler.fit_transform(train_set[feature_cols])
            val_set[feature_cols] = scaler.transform(val_set[feature_cols])
            test_set[feature_cols] = scaler.transform(test_set[feature_cols])
            joblib.dump(scaler, f'{self.args.save_path}/{self.fold}_robust_scaler.pkl')

            return train_set,val_set,test_set
        else:
            train_time_1,train_time_2,val_time = self.train_val_time_split()
            train_set_1,train_set_2, val_set,test_set = self.train_val_test_data_split_middle(grouped, cols, train_time_1,train_time_2,val_time)
            train_set = pd.concat([train_set_1,train_set_2])
            scaler = RobustScaler(quantile_range=(5, 95))
            quantiles = train_set[feature_cols].quantile([0.05, 0.95])
            quantiles = quantiles.transpose()
            quantiles.columns = ['q5', 'q95']
            for col in feature_cols:
                train_set[col] = np.clip(train_set[col], quantiles.loc[col, 'q5'], quantiles.loc[col, 'q95'])
                train_set_1[col] = np.clip(train_set_1[col], quantiles.loc[col, 'q5'], quantiles.loc[col, 'q95'])
                train_set_2[col] = np.clip(train_set_2[col], quantiles.loc[col, 'q5'], quantiles.loc[col, 'q95'])
                # val_set[col] = np.clip(val_set[col], quantiles.loc[col, 'q5'], quantiles.loc[col, 'q95'])
            # for col in feature_cols[1:]:
            #     test_set[col] = np.clip(test_set[col], quantiles.loc[col, 'q5'], quantiles.loc[col, 'q95'])
            scaler.fit(train_set[feature_cols])
            train_set_1[feature_cols] = scaler.transform(train_set_1[feature_cols])
            train_set_2[feature_cols] = scaler.transform(train_set_2[feature_cols])
            val_set[feature_cols] = scaler.transform(val_set[feature_cols])
            test_set[feature_cols] = scaler.transform(test_set[feature_cols])
            joblib.dump(scaler, f'{self.args.save_path}/{self.fold}_robust_scaler.pkl')

            return train_set_1,train_set_2, val_set, test_set

    def __read_data__(self):
        # 获取数据
        data = self.__get_data__()

        # 根据 fold 的情况处理数据
        if self.fold == 0 or self.fold == self.args.num_fold - 1:
            # 如果 fold 是第一个或最后一个，返回三个数据集
            train_data, val_data, test_data = data
        else:
            # 否则返回四个数据集
            train_data_1, train_data_2, val_data, test_data = data

        # 同时处理训练集和验证集
        if self.set_type == 0:
            if self.fold == 0 or self.fold == self.args.num_fold - 1:
                # 处理单训练集的情况
                self.train_ticker = train_data.iloc[:, 1:2]
                self.train_stamp = train_data.iloc[:, 0:1]
                self.train_set = torch.tensor(train_data.iloc[:, 3:].values)

                # 处理标签
                if self.args.pred_task == 10:
                    self.train_label = torch.tensor(train_data['y10'].values)
                elif self.args.pred_task == 20:
                    self.train_label = torch.tensor(train_data['y20'].values)
                elif self.args.pred_task == 5:
                    self.train_label = torch.tensor(train_data['y5'].values)

                # 处理验证集
                self.val_ticker = val_data.iloc[:, 1:2]
                self.val_stamp = val_data.iloc[:, 0:1]
                self.val_set = torch.tensor(val_data.iloc[:, 3:].values)

                # 处理验证集标签
                if self.args.pred_task == 10:
                    self.val_label = torch.tensor(val_data['y10'].values)
                elif self.args.pred_task == 20:
                    self.val_label = torch.tensor(val_data['y20'].values)
                elif self.args.pred_task == 5:
                    self.val_label = torch.tensor(val_data['y5'].values)
            else:
                # 处理两个训练子集的情况
                self.train_ticker_1 = train_data_1.iloc[:, 1:2]
                self.train_ticker_2 = train_data_2.iloc[:, 1:2]
                self.train_stamp_1 = train_data_1.iloc[:, 0:1]
                self.train_stamp_2 = train_data_2.iloc[:, 0:1]
                self.train_set_1 = torch.tensor(train_data_1.iloc[:, 3:].values)
                self.train_set_2 = torch.tensor(train_data_2.iloc[:, 3:].values)

                # 处理标签
                if self.args.pred_task == 10:
                    self.train_label_1 = torch.tensor(train_data_1['y10'].values)
                    self.train_label_2 = torch.tensor(train_data_2['y10'].values)
                elif self.args.pred_task == 20:
                    self.train_label_1 = torch.tensor(train_data_1['y20'].values)
                    self.train_label_2 = torch.tensor(train_data_2['y20'].values)
                elif self.args.pred_task == 5:
                    self.train_label_1 = torch.tensor(train_data_1['y5'].values)
                    self.train_label_2 = torch.tensor(train_data_2['y5'].values)

                # 处理验证集
                self.val_ticker = val_data.iloc[:, 1:2]
                self.val_stamp = val_data.iloc[:, 0:1]
                self.val_set = torch.tensor(val_data.iloc[:, 3:].values)

                # 处理验证集标签
                if self.args.pred_task == 10:
                    self.val_label = torch.tensor(val_data['y10'].values)
                elif self.args.pred_task == 20:
                    self.val_label = torch.tensor(val_data['y20'].values)
                elif self.args.pred_task == 5:
                    self.val_label = torch.tensor(val_data['y5'].values)

        # 处理测试集
        else:
            self.test_ticker = test_data.iloc[:, 1:2]
            self.test_stamp = test_data.iloc[:, 0:1]
            self.test_set = torch.tensor(test_data.iloc[:, 3:].values)

            # 处理标签
            if self.args.pred_task == 10:
                self.test_label = torch.tensor(test_data['y10'].values)
            elif self.args.pred_task == 20:
                self.test_label = torch.tensor(test_data['y20'].values)
            elif self.args.pred_task == 5:
                self.test_label = torch.tensor(test_data['y5'].values)

class Dataset_regression_dataset(Dataset):
    def __init__(self, data_x, data_y, tickers, data_stamp, seq_len):
        self.data_x = data_x
        self.data_y = data_y
        self.tickers = tickers
        self.seq_len = seq_len
        self.data_stamp = data_stamp
        
        # 创建 ticker 与其在数据中索引的映射
        self.start_indices=[]
        self.ticker_indices = {ticker: [] for ticker in self.tickers['ticker'].unique()}
        for i, ticker in enumerate(self.tickers['ticker']):
            self.ticker_indices[ticker].append(i)
        for i, (ticker, indices) in enumerate(self.ticker_indices.items()):
            self.start_indices.append(indices[0])    

        self.total_windows = 0
        self.data_length = [0]
        for ticker, indices in self.ticker_indices.items():
            num_windows = len(indices) - self.seq_len + 1  # 计算有效滑动窗口
            if num_windows > 0:
                self.total_windows += num_windows
                self.data_length.append(self.total_windows)

    def __getitem__(self, index):
        time_gra = [0, 0, 0, 0, 1]
        for i in range(len(self.data_length)):
            if index<self.data_length[i]:
                s_begin = index - self.data_length[i - 1] + self.start_indices[i - 1] # 前面是算在ticker中的相对位置，后面是算在所有数据的位置
                s_end = s_begin + self.seq_len
                seq_x = self.data_x[s_begin:s_end]
                seq_y = self.data_y[s_end-1:s_end]

                time_gra = {'ticker': str(self.tickers.iloc[s_end-1:s_end].values[0]), 'time': str(self.data_stamp['time'].iloc[s_end-1:s_end].values[0])}
                
                return seq_x, seq_y, time_gra

    def __len__(self):
        return self.total_windows


def Dataset_regression_train_val(args,fold):
    dataset = Dataset_regression(args, data_path=args.data_path,
                                 flag='train', size=args.size,
                                 train_start_year=args.train_start_year,
                                 train_end_year=args.train_end_year,
                                 val_start_year=args.val_start_year,
                                 test_year=args.test_year,
                                 ticker_type = args.ticker_type,
                                 fold = fold
                                 )
    seq_len = args.size[0]
    if dataset.fold == 0 or dataset.fold == args.num_fold - 1:
        train_dataset = Dataset_regression_dataset(dataset.train_set, dataset.train_label, dataset.train_ticker, dataset.train_stamp,seq_len)
        val_dataset = Dataset_regression_dataset(dataset.val_set,dataset.val_label, dataset.val_ticker, dataset.val_stamp,seq_len)
        return train_dataset,val_dataset
    else:
        train_dataset_1 = Dataset_regression_dataset(dataset.train_set_1, dataset.train_label_1, dataset.train_ticker_1,
                                                   dataset.train_stamp_1, seq_len)
        train_dataset_2 = Dataset_regression_dataset(dataset.train_set_2, dataset.train_label_2, dataset.train_ticker_2,
                                                   dataset.train_stamp_2, seq_len)
        val_dataset = Dataset_regression_dataset(dataset.val_set, dataset.val_label, dataset.val_ticker,
                                                 dataset.val_stamp, seq_len)
        return train_dataset_1,train_dataset_2, val_dataset


def Dataset_regression_test(args,fold):
    dataset = Dataset_regression(args, data_path=args.data_path,
                                 flag='test', size=args.size,
                                 train_start_year=args.train_start_year,
                                 train_end_year=args.train_end_year,
                                 val_start_year=args.val_start_year,
                                 test_year=args.test_year,
                                 ticker_type=args.ticker_type,
                                 fold=fold
                                 )
    seq_len = args.size[0]
    test_dataset = Dataset_regression_dataset(dataset.test_set, dataset.test_label, dataset.test_ticker, dataset.test_stamp,seq_len)
    test_loader = DataLoader(dataset=test_dataset, batch_size=128, shuffle=False, pin_memory=True,
                             drop_last=False, num_workers=10)
    return test_dataset, test_loader
