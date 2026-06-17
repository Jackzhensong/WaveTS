from model import BrainWT


def parse_model(args, node_size, node_feature_size, num_classes, timeseries_size):
    if args.model == 'BrainWT':
        model = BrainWT(args, node_feature_size, num_classes)
    else:
        raise ValueError(f"Unsupported model: {args.model}")

    return model
