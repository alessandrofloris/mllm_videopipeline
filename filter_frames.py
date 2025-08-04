import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as transforms
from torch.autograd import Variable
import torch.nn.functional as F
from PIL import Image

import os 

def filter_frames(frames_path, filter_mode = "global", filter_mode_n = 3):

    frames = os.listdir(frames_path) # the list of the original frames
    filtered_frames = [] # the list of the selected frames

    if filter_mode == "none":
        return frames
    
    model = init_model()
    frames_features = calc_features_frames(frames_path, model) # list of tuples (filename, feature_vector)

    if filter_mode == "global":
        embeddings = [embedding for _, embedding in frames_features]
        selected_frames_indices = global_filter(embeddings, filter_mode_n)
        
        filtered_frames = [frame_name for frame_name, _ in frames_features]
        filtered_frames = [filtered_frames[i] for i in selected_frames_indices]

    elif filter_mode == "block":
        # divide la lista di frame in N sottoliste
        # ogni sottolista viene passata alla funzione global_filter con N=1

        partitioned_frames_features = partition_list(frames_features, filter_mode_n)

        for partition in partitioned_frames_features:
            embedding_partition = [embedding for _, embedding in partition]
            selected_frames_indices = global_filter(embedding_partition, 1)
            frame_name, _ = partition[selected_frames_indices[-1]]
            filtered_frames = filtered_frames + [frame_name]

    return filtered_frames

def partition_list(lst, n_blocks):
    """
        Divide lst in n_blocks partizioni (più uniformi possibile)
    """
    k, m = divmod(len(lst), n_blocks)
    return [lst[i*k + min(i, m):(i+1)*k + min(i+1, m)] for i in range(n_blocks)]

def global_filter(embeddings, N):

    embeddings = torch.stack(embeddings)  # shape: (num_frames, embedding_dim)
    num_frames = embeddings.size(0)

    # Step 1: scegli il primo indice (es. quello più lontano dalla media)
    mean_vec = embeddings.mean(dim=0, keepdim=True)
    dists_from_mean = cosine_distance(mean_vec, embeddings)
    first_idx = torch.argmax(dists_from_mean).item()
    selected_indices = [first_idx]

    # Step 2: greedy selection
    for _ in range(N - 1):
        remaining_indices = list(set(range(num_frames)) - set(selected_indices))
        candidates = embeddings[remaining_indices]  # shape: (R, D)
        selected = embeddings[selected_indices]     # shape: (S, D)

        # Calcola la distanza coseno di ogni candidato rispetto ai selezionati
        dists = []
        for c in candidates:
            # c: (D,) → (1, D)
            c = c.unsqueeze(0)
            dist_to_selected = cosine_distance(c, selected)  # shape: (S,)
            dists.append(dist_to_selected.min().item())      # distanza dal più vicino

        # Scegli il candidato più lontano dal set selezionato
        next_idx = remaining_indices[torch.tensor(dists).argmax().item()]
        selected_indices.append(next_idx)

    return selected_indices


def cosine_distance(x, y):
    # x: (1, D), y: (N, D) => output: (N,)
    return 1 - F.cosine_similarity(x, y)

def calc_features_frames(frames_path, model):

    features_data = []

    for filename in os.listdir(frames_path):
        frame_path = os.path.join(frames_path, filename)
        frame = Image.open(frame_path)
        if frame is None:
            print(f"Error reading image: {filename}")
            continue
        features = model(frame)
        features_data.append((filename, features))

    return features_data


def init_model():

    # Selecting ResNet18 as our model
    model = models.resnet18(weights='DEFAULT')

    # Selecting the desired layer to extract features from
    layer = model._modules.get('avgpool')

    # Set model to evaluation mode
    model.eval()

    #scaler = transforms.Resize((224, 224))
    normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                    std=[0.229, 0.224, 0.225])
    to_tensor = transforms.ToTensor()

    def calc_features_vector(frame):

        # 1. Create a PyTorch Variable with the transformed image
        t_img = Variable(normalize(to_tensor(frame)).unsqueeze(0))

        # 2. Create a vector of zeros that will hold our feature vector
        #    The 'avgpool' layer has an output size of 512
        my_embedding = torch.zeros(512)
        
        # 3. Define a function that will copy the output of a layer
        def copy_data(m, i, o):
            my_embedding.copy_(o.data.reshape(o.data.size(1)))
        
        # 4. Attach that function to our selected layer
        h = layer.register_forward_hook(copy_data)
        
        # 5. Run the model on our transformed image
        model(t_img)
        
        # 6. Detach our copy function from the layer
        h.remove()
        
        # 7. Return the feature vector
        return my_embedding
    
    return calc_features_vector

