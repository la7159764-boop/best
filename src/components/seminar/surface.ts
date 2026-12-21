import { ImageLoader, Texture } from 'three'

// Allocate GPU storage only after the final dimensions are known.
export function surface(file: string, fallback: string) {
  const texture = new Texture()
  const ready = new ImageLoader().loadAsync(import.meta.env.BASE_URL + 'surfaces/' + file)
    .catch(error => {
      console.warn('使用备用材质', file, error)
      const pixel = document.createElement('canvas')
      pixel.width = pixel.height = 1
      const ctx = pixel.getContext('2d')!
      ctx.fillStyle = fallback
      ctx.fillRect(0, 0, 1, 1)
      return pixel
    })
    .then(image => {
      texture.image = image
      texture.needsUpdate = true
    })
  return { texture, ready }
}
