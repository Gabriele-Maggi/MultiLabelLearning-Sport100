from skimage.graph import RAG
import numpy as np
from skimage.feature import local_binary_pattern
import os
from skimage import color, graph, io, segmentation
import matplotlib.pyplot as plt
import numpy as np
from skimage import color, filters, morphology, util, img_as_float

def precoumpute_lbp(image):
    luminance = image @ [0.2125, 0.7154, 0.0721]
    lbp_image = local_binary_pattern(luminance, P=8, R=1)
    return lbp_image



def white_patch_with_gradient_mask(image, dilation_radius=3, threshold=0.1, use_flat_areas=True):
    img_float = img_as_float(image)
    gray = color.rgb2gray(img_float)
    
    gradient = filters.sobel(gray)

    selem = morphology.disk(dilation_radius)
    expanded_gradient = morphology.dilation(gradient, selem)
    
    norm_gradient = expanded_gradient / (expanded_gradient.max() + 1e-8)
    
    if use_flat_areas:
        # Mask = 1 for flat areas (low gradient), 0 for edges
        mask = norm_gradient < threshold
    else:
        # Mask = 1 for edges (high gradient), 0 for flat areas
        mask = norm_gradient >= threshold

    # 6. Find the Max (White Point) per channel WITHIN the mask
    balanced_image = np.zeros_like(img_float)
    
    if np.sum(mask) == 0:
        print("Warning: Mask is empty. Returning original image.")
        return img_float, mask

    for channel in range(3):
        ch_data = img_float[:, :, channel]
        masked_pixels = ch_data[mask]
        
        if masked_pixels.size > 0:
            channel_max = masked_pixels.max()
        else:
            channel_max = 1.0 
        if channel_max == 0: channel_max = 1.0

        scale_factor = 1.0 / channel_max
        balanced_image[:, :, channel] = np.clip(ch_data * scale_factor, 0, 1)

    return balanced_image, mask

def compute_color_feature(image):

    # White balance to ensure LAB correct conversion
    wb_image, _ = white_patch_with_gradient_mask(image)
    # plt.imshow(wb_image)
    # plt.savefig("debug_whitebalance.png")
    lab_image = color.rgb2lab(image)
    
    a_channel = lab_image[:, :, 1]
    b_channel = lab_image[:, :, 2]

    h = np.arctan2(b_channel, a_channel)
    # c = np.sqrt(a_channel**2 + b_channel**2)
   
    # fig, axes = plt.subplots(1, 2, figsize=(20, 8), sharex=True, sharey=True)
    # ax = axes.ravel()

    # ax[0].imshow(c)
    # ax[0].set_title("Immagine Originale")
    # ax[0].axis("off")

    # ax[1].imshow(h)
    # ax[1].set_title(f"Superpixel SLIC")
    # ax[1].axis("off")

    # plt.savefig("debug_whitebalance.png")

    return lab_image, h


def compute_lbp_histogram(lbp_image, mask):
    """
    Compute LBP histogram for a superpixel region.

    Args:
        lbp_image: Pre-computed LBP image
        mask: Boolean mask for the superpixel
        
    Returns:
        Normalized LBP histogram
    """
    # Extract LBP values for the masked region
    lbp_values = lbp_image[mask]
    # For uniform LBP with P=8, we have 59 bins (58 uniform patterns + 1 non-uniform)
    n_bins = 16  # You can use 59 for full uniform LBP or reduce for efficiency
    lbp_hist, _ = np.histogram(lbp_values, bins=n_bins, range=(0, n_bins))
    # Normalize
    lbp_hist = lbp_hist.astype(np.float32) / (np.sum(lbp_hist) + 1e-7)
    return lbp_hist




def superpixels(image, n_segments, compactness):
    labels_slic = segmentation.slic(
        image, n_segments=n_segments, compactness=compactness, channel_axis=-1
    )
    return labels_slic

def compute_rag(image, labels):
    #initialize the RAG
    graph = RAG(labels, connectivity=2)

    #lets say we want for each node on the graph a label, a pixel count and a total color 
    for n in graph:
        graph.nodes[n].update({
            'labels': [n],
            'n_pixel': 0,
            'total color': np.array([0, 0, 0], dtype=np.double), # Color feature
            'lab color': np.array([0, 0, 0], dtype=np.double),
            'lbp': np.array([])
            })
        
    #give them values
    # 
    
    lbp_image = precoumpute_lbp(image)
    lab_image, h = compute_color_feature(image) 

    plt.imshow(lbp_image)
    plt.savefig('debug_lbp.png')

    for index in np.ndindex(labels.shape):
        current = labels[index]
        graph.nodes[current]['n_pixel'] += 1
        graph.nodes[current]['total color'] += image[index]
        
        graph.nodes[current]['lab color'] += h[index]
        
        mask = (labels == current)
        graph.nodes[current]['lbp'] = compute_lbp_histogram(lbp_image, mask)
    print("Graph created")

    alpha = 1
    #calculate your own weights here
    for x, y, d in graph.edges(data=True):
        
        color_x = graph.nodes[x]['lab color'] / graph.nodes[x]['n_pixel']
        color_y = graph.nodes[y]['lab color'] / graph.nodes[y]['n_pixel']

        color_distance = np.linalg.norm(color_x - color_y)

        lbp_x = graph.nodes[x]['lbp']
        lbp_y = graph.nodes[y]['lbp']

        lbp_distance = np.linalg.norm(lbp_x - lbp_y)
        
        my_weight = alpha * color_distance + (1 - alpha) * lbp_distance
        d['weight'] = my_weight
        print(my_weight)
    return graph


if __name__ == "__main__":
    dataset_folder = "./exam_dataset/train/skydiving/"

    if not os.path.exists(dataset_folder):
        print(f"Errore: La cartella del dataset '{dataset_folder}' non esiste.")
    else:
        image_files = [
            f
            for f in os.listdir(dataset_folder)
            if f.lower().endswith((".png", ".jpg", ".jpeg", ".gif", ".bmp"))
        ]
        if not image_files:
            print(f"Nessuna immagine trovata nella cartella '{dataset_folder}'.")
        else:
            full_image_path = os.path.join(dataset_folder, image_files[0])

    try:
        img = io.imread(full_image_path)
    except FileNotFoundError:
        print(f"Errore: Immagine non trovata a {full_image_path}.")
    except Exception as e:
        print(f"Errore durante il caricamento dell'immagine: {e}")
       
    # img = compute_color_feature(img)
    img = img_as_float(img)

 

    labels = superpixels(img, 400, 10)
    rag = compute_rag(img, labels) 

    labels_merged = graph.cut_threshold(labels, rag, thresh=0.12)

    img_slic_boundaries = segmentation.mark_boundaries(
        img, labels, color=(1, 0, 0)
    )

    # Colora ogni superpixel merged con un colore distinto da una colormap
    unique_labels = np.unique(labels_merged)
    cmap = plt.cm.get_cmap("tab20", len(unique_labels))
    color_mask = np.zeros((*labels_merged.shape, 4))  # RGBA
    for i, lbl in enumerate(unique_labels):
        color_mask[labels_merged == lbl] = cmap(i)

    fig, axes = plt.subplots(1, 3, figsize=(20, 8), sharex=True, sharey=True)
    ax = axes.ravel()

    ax[0].imshow(img)
    ax[0].set_title("Immagine Originale")
    ax[0].axis("off")

    ax[1].imshow(img_slic_boundaries)
    ax[1].set_title(f"Superpixel SLIC (n={len(np.unique(labels))})")
    ax[1].axis("off")

    # Immagine originale in trasparenza + maschera colorata per ogni superpixel merged
    ax[2].imshow(img)
    ax[2].imshow(color_mask, alpha=0.6)
    ax[2].set_title(f"Superpixel Merged (n={len(unique_labels)})")
    ax[2].axis("off")

    plt.tight_layout()
    plt.savefig("slic_test.png")
    