import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import os

# Suppress scientific notations
np.set_printoptions(suppress=True)

def low_rank_approx(U, S, Vt, rates):
    """
    Parameters:
    U: Left singular vectors
    S: Diagonal matrix of singular values of A
    Vt: Right singular vectors
    rates: Rates of singular values' summation to find rank k for approximation

    Returns:
    approx: Array of k new low rank approximations of matrix A
    """
    # Calculate trace of S
    sum_S = np.trace(S)
    cumulative_sum_S = np.cumsum(np.diag(S))
    approx = []

    for rate in rates:
        # Find rank k
        k = np.searchsorted(cumulative_sum_S / sum_S, rate) + 1
        print(k)

        # Transform U, S, Vt to their rank k version
        U_k = U[:, :k]
        S_k = S[:k, :k]
        Vt_k = Vt[:k, :]

        # Dot mutiply to form rank k approximation of A
        A_k = U_k@S_k@Vt_k

        approx.append(A_k)
    return approx

def SVD(A):
    """
    Computes SVD of matrix A with library functions

    Parameters:
    A: Image matrix 

    Returns:
    U: Left singular vectors
    S: Diagonal matrix of singular values of A
    Vt: Right singular vectors
    """
    # Calculate SVD of A with numpy
    U, S, Vt = np.linalg.svd(A)
    U = np.round(U, 4)
    S = np.diag(np.round(S, 4))
    Vt = np.round(Vt, 4)

    return U, S, Vt
    
try:
    # Test for folderpath (Change folder path if neccessary)
    folderpath = r'C:\Users\Jensen\Documents\APAI4012\Project\FigureExample_Q2'
    filenames = os.listdir(folderpath)

except Exception as e:
    print("Filepath not found")
    filenames = []

for i in filenames:
    try:
        # Test for img path
        img_path = os.path.join(folderpath, i)

        # Convert Grayscale
        img  = Image.open(img_path).convert('L')

        # Transform gray image into matrix A
        A = np.array(img)
        U, S, Vt = SVD(A)

        rates = [0.5, 0.75, 0.9, 0.95, 0.99]
        approx_A = low_rank_approx(U, S, Vt, rates)

        plt.figure(figsize=(20, 5))
        img_num = len(approx_A) + 1

        # Plot original image
        plt.subplot(1, img_num, 1)
        plt.imshow(A, cmap='gray')
        plt.title('Original Image')
        plt.axis('off')

        # Plot low rank approximations of image to compare 
        for i, (A_k, rate) in enumerate(zip(approx_A, rates), start=2):
            plt.subplot(1, img_num, i)
            plt.imshow(A_k, cmap='gray')
            plt.title(f'Rate: {rate:.2f}')
            plt.axis('off')

        plt.show()
            

    except Exception as e:
        # Show cause of error
        print(f"Error processing {i}: {e}")
    
    

   



