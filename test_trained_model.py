import time
import os
from common_utils import *
from params import configs
from tqdm import tqdm
from data_utils import pack_data_from_config
from common_utils import setup_seed
from model.main_model import DANIEL as Model
from pgmpo_loss import total_tardiness
os.environ["CUDA_VISIBLE_DEVICES"] = configs.device_id
import torch

device = torch.device(configs.device)
test_time = time.strftime("%Y%m%d_%H%M%S", time.localtime(time.time()))

if configs.test_backbone == 'dan':
    # original DAN (single policy, trained with PPO + entropy bonus); used for Fig. 4b
    from dan_baseline.main_model import DANIEL as DANModel
    model = DANModel(configs)
else:
    model = Model(configs)


def evaluate_objective(env, objective):
    if objective == 'makespan':
        return np.array(env.current_makespan, dtype=float)
    return total_tardiness(env)


def test_sampling_strategy(config, data_set, model_path, sample_times, seed):
    """
        test the model on the given data using the sampling strategy
    :param data_set: test data
    :param model_path: the path of the model file
    :param seed: the seed for testing
    :return: per-instance [best objective, time] and, if config.diversity,
             per-instance [mean trajectory entropy, unique-solution ratio]
    """
    setup_seed(seed)
    test_result_list = []
    diversity_list = []
    state_dict = torch.load(model_path, map_location=device, weights_only=False)
    if isinstance(state_dict, dict) and 'model' in state_dict and 'optimizer' in state_dict:
        state_dict = state_dict['model']      # a resume checkpoint was passed
    model.load_state_dict(state_dict)
    model.eval()

    bit_dim = config.bit_dim
    n_j = data_set[0][0].shape[0]
    n_op, n_m = data_set[1][0].shape
    from fjsp_env_same_op_nums import FJSPEnvForSameOpNums
    env = FJSPEnvForSameOpNums(n_j, n_m)

    for i in tqdm(range(len(data_set[0])), file=sys.stdout, desc="progress", colour='blue'):
        # copy the testing environment
        JobLength_dataset = np.tile(np.expand_dims(data_set[0][i], axis=0), (sample_times, 1))
        OpPT_dataset = np.tile(np.expand_dims(data_set[1][i], axis=0), (sample_times, 1, 1))

        state = env.set_initial_data(JobLength_dataset, OpPT_dataset)
        t1 = time.time()

        bit_seed = torch.arange(2 ** bit_dim, device=device)
        bit_vectors = ((bit_seed.unsqueeze(1) >> torch.arange(bit_dim - 1, -1, -1, device=device)) & 1).float()
        num = bit_vectors.size(0)

        if sample_times <= num:
            idx = torch.randperm(num, device=device)[:sample_times]
        else:
            idx = torch.randint(num, (sample_times,), device=device)
        bit_vector = bit_vectors[idx]

        entropy_sum = torch.zeros(sample_times, device=device)
        actions = []

        while True:
            with torch.no_grad():
                inputs = dict(fea_j=state.fea_j_tensor,  # [100, N, 10]
                              op_mask=state.op_mask_tensor,  # [100, N, N]
                              candidate=state.candidate_tensor,  # [100, J]
                              fea_m=state.fea_m_tensor,  # [100, M, 8]
                              mch_mask=state.mch_mask_tensor,  # [100, M, M]
                              comp_idx=state.comp_idx_tensor,  # [100, M, M, J]
                              dynamic_pair_mask=state.dynamic_pair_mask_tensor,  # [100, J, M]
                              fea_pairs=state.fea_pairs_tensor)  # [100, J, M]
                if config.test_backbone == 'dan':
                    pi, _ = model(**inputs)
                else:
                    pi = model(**inputs, bit_vector=bit_vector)

            action_envs, _ = sample_action(pi)
            if config.diversity:
                # step-wise entropy of the policy; summed over the trajectory = "trajectory entropy"
                entropy_sum += torch.distributions.Categorical(pi).entropy()
                actions.append(action_envs.cpu().numpy())
            state, _, done = env.step(action_envs.cpu().numpy())

            if done.all():
                break

        t2 = time.time()

        objective = evaluate_objective(env, config.objective)
        test_result_list.append([np.min(objective), t2 - t1])
        if config.diversity:
            seqs = np.stack(actions, axis=1)                         # [sample_times, steps]
            unique_ratio = len(np.unique(seqs, axis=0)) / sample_times
            diversity_list.append([entropy_sum.mean().item(), unique_ratio])
    return np.array(test_result_list), np.array(diversity_list)


def main(config):
    """
        test the trained model following the config and save the results
    """
    setup_seed(config.seed_test)
    if not os.path.exists('./test_results'):
        os.makedirs('./test_results')

    # collect the path of test models
    test_model = []

    if config.test_backbone == 'dan':
        test_model.append(('./dan_baseline/DAN_SD1_10x5.pth', 'DAN_10x5'))
    else:
        for model_name in config.test_model:
            test_model.append((f'./trained_network/{config.model_source}/{model_name}.pth', model_name))

    # collect the test data
    test_data = pack_data_from_config(config.data_source, config.test_data)
    model_prefix = "DANIELS"
    obj_tag = '' if config.objective == 'makespan' else f'_{config.objective}'

    for data in test_data:
        print("-" * 25 + "Test Learned Model" + "-" * 25)
        print(f"test data name: {data[1]}")
        print(f"test mode: {model_prefix}, objective: {config.objective}")
        save_direc = f'./test_results/{config.data_source}/{data[1]}'
        if not os.path.exists(save_direc):
            os.makedirs(save_direc)

        for model in test_model:
            save_path = save_direc + f'/Result_{model_prefix}+{model[1]}_{data[1]}{obj_tag}.npy'
            if (not os.path.exists(save_path)) or config.cover_flag:
                print(f"Model name : {model[1]}")
                print(f"data name: ./data/{config.data_source}/{data[1]}")
                print("Test mode: Sample")
                save_result, diversity = test_sampling_strategy(config, data[0], model[0],
                                                                config.sample_times, config.seed_test)
                print(f"{config.objective}(sampling): ", save_result[:, 0].mean())
                print(f"time: ", save_result[:, 1].mean())
                np.save(save_path, save_result)
                if config.diversity:
                    div_path = save_direc + f'/Diversity_{model_prefix}+{model[1]}_{data[1]}.npy'
                    print(f"trajectory entropy: {diversity[:, 0].mean():.2f}, "
                          f"unique solutions: {100 * diversity[:, 1].mean():.1f}%")
                    np.save(div_path, diversity)


if __name__ == '__main__':
    main(configs)
