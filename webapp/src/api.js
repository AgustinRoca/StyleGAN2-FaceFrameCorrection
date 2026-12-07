// Where the face generator API runs. Set VUE_APP_API_URL when serving or building the webapp to use another server.
export const API_URL = process.env.VUE_APP_API_URL || 'http://localhost:5000'

// What to tell the user when a request fails: the API's own message if it sent one
export function errorMessage(e) {
    if (e.response && e.response.data && e.response.data.message) {
        return e.response.data.message
    }
    return 'Error'
}
