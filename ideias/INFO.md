# Project 1

<img src="image.png" alt="architecture" width="400" style="display:block; margin:auto;padding:24px;"/>

1. The compressor must be lossless
2. The coding stage must use arithmetic coding/decoding or an equivalent range coder/decoder.
3. The implementation must run in Linux, using a maximum of 8 GB ofRAM.
4. A benchmark against state-of-the-art compressors (e.g., gzip, bzip2, lzma/xz,zstd):
   - compressed size (bytes)
   - compression rate per symbol (e.g., bits/symbol)
   - compression time
   - decompression time

## Notes

- Focus on equilibrium between compression capability, compression speed, and decompression speed
- Extra points to new methodologies/implementations and to high flexibility of the compressor regarding the input data

## Deliveries

- Apresentacao de 10 minutos (com slides e demonstracao)
- Relatorio de 6 paginas (sem ultrapassar)
- [Template](https://www.overleaf.com/latex/templates/style-and-template-for-preprints-arxiv-bio-arxiv/pkzcrhzcdxmc)

## Dumb Ideas

- Have a lot of otimizations like the zstd
- Multi threading
-

## Types of models

A melhor abordagem é ter uma heurística que escolhe ou adapta o modelo dinamicamente:

- Para Texto e Código-Fonte (.txt, .html, .rs, .json):
  A Abordagem: O texto humano e o código têm padrões locais fortíssimos.
  O Modelo Ideal: PPM. O PPM compreende a gramática natural e a sintaxe (como public fn em Rust).

- Para Ficheiros Binários e Executáveis (.exe, .dll, bases de dados não encriptadas):
  A Abordagem: O código máquina tem repetições de instruções e endereços de memória a longas distâncias, mas menos previsibilidade local do que o texto.
  O Modelo Ideal: Uma combinação de LZ77 (para capturar repetições longas) acoplado a um modelo Markov de contexto curto para os literais residuais, tudo alimentado no codificador aritmético. (É basicamente assim que o LZMA do 7-zip funciona).

- Para Ficheiros Multimédia Brutos (Imagens BMP, Áudio WAV):
  A Abordagem: Os bytes em ficheiros multimédia representam sinais físicos, não símbolos lógicos. O byte seguinte é geralmente muito parecido matematicamente com o byte anterior ou o byte acima dele (numa imagem).
  O Modelo Ideal: Previsão Linear / Diferencial. Em vez de tentar prever a probabilidade de um pixel exato, o modelo calcula a diferença entre o pixel atual e os vizinhos. Apenas a probabilidade deste erro residual é enviada ao codificador aritmético.

- Para Ficheiros já Comprimidos (JPEG, MP3, MP4, ZIP):
  A Abordagem: Estes dados assemelham-se a ruído branco (entropia altíssima).
  O Modelo Ideal: Não há muito a fazer. O melhor modelo aqui é simplesmente detetar que os dados já estão comprimidos (verificando se a distribuição de bytes é completamente uniforme) e fazer um bypass, guardando os dados em bruto sem passar pelo codificador aritmético para poupar tempo da CPU.

- Verificar o DeepZip (Usar uma LSTM para alimentatr o codificador aritmético)
