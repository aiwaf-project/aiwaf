// A real AdonisJS router, exported as the app: init reads its routes from router.toJSON().
import { RouterFactory } from '@adonisjs/http-server/factories'

const router = new RouterFactory().create()
router.get('/users', '#controllers/users_controller.index')
router.post('/users', '#controllers/users_controller.store')
router.get('/inline', ({ request }) => ({ tag: request.qs().tag }))
router.resource('posts', '#controllers/posts_controller').only(['index', 'store'])
router.commit()

export default router
