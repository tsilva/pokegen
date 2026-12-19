<p align="center">
  <img src="logo.png" alt="Pokegen Sprite Foundry logo" width="240">
  <br>
  <!-- repo-tagline:start -->
  <strong>🎨 Generate Pokémon images with VAEs and adversarial fine-tuning 🧪</strong>
  <!-- repo-tagline:end -->
</p>

<p align="center">
  <a href="https://github.com/tsilva/pokegen/blob/main/README.md#explore-the-dataset"><img src="https://img.shields.io/badge/Python-3-blue" alt="Python 3" /></a>
  <a href="https://github.com/tsilva/pokegen/blob/main/LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue" alt="MIT license" /></a>
</p>

Pokegen is an experimental workspace for training variational autoencoders on Pokémon artwork, fine-tuning the decoder and sampling new images.

## Explore the dataset

With Python 3, run this from the checkout root.

```sh
python3 serve.py --no-open
```

Open the printed local URL. Select a generation or choose **Random** to inspect an entry in the Pokédex. Stop the server with Ctrl+C.

The checkout includes [species metadata](data/metadata.json). Artwork and sprites need a separate [dataset download](download_dataset.py). The browser can show metadata before those images are available.

For the training pipeline, see [VAE training](train_vae.py), [adversarial fine-tuning](finetune_gan.py) and [sampling](sample.py).

## License

[MIT License](LICENSE).
