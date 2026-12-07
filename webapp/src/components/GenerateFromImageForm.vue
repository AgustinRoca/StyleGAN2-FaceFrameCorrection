<template>
<v-container style="width: 70vw">
    <v-form v-model="valid" @submit="submit">
            <v-row>
                <v-col md="9">
                    <v-file-input
                    counter
                    truncate-length="50"
                    v-model="image"
                    show-size
                    @change="preview_image"
                    @click:clear="preview_image"
                    accept="image/*"
                    />
                </v-col>
                <v-col md="2">
                    <v-btn
                    color="primary"
                    class="mr-4"
                    type="submit"
                    :disabled="image.length === 0 || isLoading"
                    >
                    Generate
                    </v-btn>
                </v-col>
                <v-col md="1">
                    <v-progress-circular
                                indeterminate
                                color="primary"
                                v-if="isLoading"
                    ></v-progress-circular>
                </v-col>
            </v-row>
            <v-row>
                <v-col md="9" class="d-flex justify-center">
                    <v-img contain max-width="50%" :src="url" />
                </v-col>
                <v-spacer></v-spacer>
            </v-row>
    </v-form>
</v-container>
</template>

<script>
    import axios from 'axios'
    import { API_URL, errorMessage } from '../api'
    export default {
        data: () => ({
            image: [],
            url: null,
            isLoading: false,
            valid: false,
        }),
        methods : {
            submit(){
                let formData = new FormData();
                let reader = new FileReader();
                reader.readAsDataURL(this.image[0]);
                reader.onload = () => {
                    formData.append('file', reader.result)
                    this.isLoading = true
                    axios({
                        url: API_URL + '/latentspace',
                        method: 'post',
                        data: formData,
                        headers: { "Content-Type": "multipart/form-data" },
                    }).then((response) => {
                        this.$emit('generated', response.data.imgs_bytes, response.data.zs)
                    }).catch((e) => {
                        alert(errorMessage(e))
                    }).finally(() => {
                        this.isLoading = false
                    })
                };
                reader.onerror = function (error) {
                    console.log('Error: ', error);
                };
            },
            preview_image() {
                if(this.image.length === 0) {
                    this.url = null
                    return;
                }
                this.url= URL.createObjectURL(this.image[0]);
            },
        },
    }
</script>