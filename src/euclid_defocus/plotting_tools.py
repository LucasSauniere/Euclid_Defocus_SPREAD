

def set_matplotlib_params(use_tex=True,fontsize_offset=6):
    """
    Set matplotlib parameters for consistent styling across plots.
    """
    import matplotlib

    matplotlib.rcParams.update({
                                "axes.labelsize": 12+fontsize_offset,"font.size": 12+fontsize_offset,"legend.fontsize": 12+fontsize_offset,"xtick.labelsize": 10+fontsize_offset,"ytick.labelsize": 10+fontsize_offset,                
    })
    if use_tex : 
        matplotlib.rcParams.update({
        "text.usetex": True,"font.family": "serif","font.serif": ["Times New Roman"],               
    })
    else : 
        matplotlib.rcParams.update({
        "text.usetex": False,"font.family": "sans-serif","font.sans-serif": ["Arial"],               
    })
        
from matplotlib import pyplot as plt
import numpy as np

def plot_grid_psf(psfs, labels=None, title=None):
    n_rows = 1
    try:
        n_cols = psfs.shape[0]
    except:
        n_cols = len(psfs)
    # Convert to numpy array for safe positional indexing
    psfs_arr = np.array(psfs)
    if labels is not None:
        labels_arr = np.array(labels)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(min(n_cols, 10)*2, 4))
    if n_cols == 1:
        axes = [axes]
    for i in range(n_rows):
        for j in range(n_cols):
            idx = i * n_cols + j
            ax = axes[j] if n_rows == 1 else axes[i, j]
            ax.imshow(psfs_arr[idx], cmap='gist_stern')
            ax.axis('off')
            if labels is not None:
                ax.set_title(f'{labels_arr[idx]}', fontsize=14, color='white')
    fig.patch.set_facecolor('xkcd:dark grey')
    plt.suptitle('PSF Grid' if title is None else title, fontsize=16, color='white',
                 y=0.75 if labels is None else 0.85)
    plt.tight_layout()
    plt.show()

def plot_star_comparison(gaia_table, n_examples=10):
    """
    Plot comparison of star crops using original vs corrected positions.
    """
    # Create the comparison plot
    fig, axes = plt.subplots(1, n_examples, figsize=(20, 6))
    # Generate random indices within the size of gaia_table
    selected_indices = np.random.choice(len(gaia_table), size=n_examples, replace=False)

    for col, star_idx in enumerate(selected_indices):
        try : 
            crop = gaia_table["star_crops"][star_idx]
        except :
            crop = gaia_table['star_crops'].iloc[star_idx]
        
        im1 = axes[col].imshow(crop, origin='lower', cmap='gist_stern')

        axes[col].set_title(f'Star {star_idx+1}')
        # axes[col].set_xlabel('X pixel')
        # axes[col].set_ylabel('Y pixel')

        # Add crosshair at center
        center = crop.shape[0] // 2 - 0.5
        axes[col].axhline(center, color='white', alpha=0.7, linewidth=3, linestyle='--')
        axes[col].axvline(center, color='white', alpha=0.7, linewidth=3, linestyle='--')

        # Add colorbar
        # plt.colorbar(im1, ax=axes[col], fraction=0.046, pad=0.04)

    plt.tight_layout()
    plt.show()
    
# import holoviews as hv
# from bokeh.models import HoverTool

# from IPython.display import display, HTML

# display(HTML(
#     '<head>'
#     '<script type="text/javascript" async'
#     '  src="https://cdnjs.cloudflare.com/ajax/libs/mathjax/2.7.1/MathJax.js?config=TeX-MML-AM_SVG">'
#     '</script>'
#     '</head>'
# ))

# hv.extension('bokeh')

# ############################################## GRAPHICS ##################################################################################
# MyHover1 = HoverTool(
#     tooltips=[
#         ( 'Y', '$x{int}'),
#         ( 'Z', '$y{int}'),
#         # ("(x,y)", "($x, $y)"),
#         ( 'ADU', '@image{int}'),
#             ])

# imopts = dict(
#     # title='Original image',
#     cmap='Reds',
#     # cnorm='eq_hist',
#     colorbar=True,
#     height=600, width=800,
#     # tools=['hover']
#     tools = [MyHover1]
#             )

# def plot_psf(image):
#     lay = hv.Image((np.arange(40),np.arange(40),image)).opts(cnorm='eq_hist',
#                                                                               **imopts) 
#     return(lay.hist())