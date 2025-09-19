import cv2
import os
import glob

def tratar_imagens(pasta_origem, pasta_destino='ajeitado'):
    # Verifica se a pasta de origem existe
    if not os.path.exists(pasta_origem):
        print(f"Erro: A pasta '{pasta_origem}' não existe.")
        return
    
    # Cria a pasta de destino se não existir
    if not os.path.exists(pasta_destino):
        os.makedirs(pasta_destino)
        print(f"Pasta '{pasta_destino}' criada.")
    
    # Busca apenas arquivos de imagem comuns
    extensoes = ['*.jpg', '*.jpeg', '*.png', '*.bmp', '*.tiff', '*.tif', 
                 '*.JPG', '*.JPEG', '*.PNG', '*.BMP', '*.TIFF', '*.TIF']
    arquivos = []
    for ext in extensoes:
        arquivos.extend(glob.glob(os.path.join(pasta_origem, ext)))
    
    # Remove duplicatas (caso existam)
    arquivos = list(set(arquivos))
    
    if not arquivos:
        print(f"Nenhuma imagem encontrada na pasta '{pasta_origem}'.")
        return
    
    print(f"Processando {len(arquivos)} imagens...")
    
    processadas = 0
    for arquivo in arquivos:
        try:
            nome_arquivo = os.path.splitext(os.path.basename(arquivo))[0]  # Remove extensão original
            
            # Lê a imagem
            imagem = cv2.imread(arquivo)
            if imagem is None:
                print(f"Erro ao ler: {arquivo}")
                continue
            
            # Converte para escala de cinza (correção: BGR2GRAY ao invés de RGB2GRAY)
            imagem_cinza = cv2.cvtColor(imagem, cv2.COLOR_BGR2GRAY)
            
            # Aplica threshold (correção: usar + ao invés de or)
            _, imagem_tratada = cv2.threshold(imagem_cinza, 127, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            
            # Salva a imagem processada
            caminho_saida = os.path.join(pasta_destino, f'{nome_arquivo}.png')
            cv2.imwrite(caminho_saida, imagem_tratada)
            
            processadas += 1
            print(f"Processada: {nome_arquivo}")
            
        except Exception as e:
            print(f"Erro ao processar {arquivo}: {str(e)}")
            continue
    
    print(f"\nProcessamento concluído! {processadas} imagens processadas com sucesso.")

# Exemplo de uso
if __name__ == "__main__":
    tratar_imagens("bdcaptcha")