from load_data import init_dataloader, data_provider
from train import Train, TrainHCP
import warnings
from tools import seed_everything
import torch
import numpy as np
from params import parser
from load_model import parse_model


if __name__ == "__main__":
    args = parser.parse_args()
    warnings.filterwarnings("ignore")

    acc_list = []
    auc_list = []
    sen_list = []
    spec_list = []
    f1_list = []

    for it in range(args.runs):
        seed_everything(args.seed + it)

        if args.dataset in ["Neurocon", "Taowu"]:
            dataloaders, node_size, node_feature_size, num_classes, timeseries_size = data_provider(args, it)
        else:
            dataloaders, node_size, node_feature_size, num_classes, timeseries_size = init_dataloader(args, it)

        model = parse_model(args, node_size, node_feature_size, num_classes, timeseries_size).to(args.device)

        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.wd)

        if args.dataset == "ABIDE":
            training = Train(args, model, optimizer, dataloaders)
        else:
            training = TrainHCP(args, model, optimizer, dataloaders)

        t_acc,t_auc,t_sen,t_spec,f1_macro = training.train()
       

        acc_list.append(t_acc)
        auc_list.append(t_auc)
        sen_list.append(t_sen)
        spec_list.append(t_spec)
        f1_list.append(f1_macro)

    print("test acc: {:.2f} ± {:.2f}".format(np.mean(acc_list), np.std(acc_list)))
    print("test auc: {:.2f} ± {:.2f}".format(np.mean(auc_list)*100, np.std(auc_list)*100))
    print("test sen: {:.2f} ± {:.2f}".format(np.mean(sen_list)*100, np.std(sen_list)*100))
    print("test spe: {:.2f} ± {:.2f}".format(np.mean(spec_list)*100, np.std(spec_list)*100))
    print("test f1: {:.2f} ± {:.2f}".format(np.mean(f1_list)*100, np.std(f1_list)*100))
    print(args)
    print(acc_list)
    print(auc_list)
    print(sen_list)
    print(spec_list)
    print(f1_list)
