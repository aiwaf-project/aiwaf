// A resource controller with its own index and store.
export default class PostsController {
  async index({ request }) {
    return { tag: request.qs().tag, page: Number(request.input('page')) };
  }

  async store({ request }) {
    const { title } = request.body();
    return { title };
  }
}
