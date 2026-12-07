<template>
<v-form v-model="valid" @submit.prevent="submit">
    <v-container style="width: 70vw">
        <v-row>
            <v-col>
                <v-text-field
                    v-model="id1"
                    :rules="amountRules"
                    label="From ID"
                    required
                    type="number"
                ></v-text-field>
            </v-col>
            <v-col>
                <v-text-field
                    v-model="id2"
                    :rules="amountRules"
                    label="To ID"
                    required
                    type="number"
                ></v-text-field>
            </v-col>
        </v-row>
        <v-row>
            <v-col>
                <v-btn
                color="primary"
                class="mr-4"
                type="submit"
                :disabled="isLoading"
                >
                Get images
                </v-btn>
                <v-progress-circular
                    indeterminate
                    color="primary"
                    v-if="isLoading"
                ></v-progress-circular>
            </v-col>
        </v-row>
    </v-container>
  </v-form>
</template>

<script>
    import axios from 'axios'
    import { API_URL, errorMessage } from '../api'
    export default {
        data: () => ({
        isLoading: false,
        valid: false,
        id1: '',
        id2: '',
        amountRules: [
            v => !!v || 'Amount is required',
            v => Number.isInteger(Number(v)) || 'Amount must be an integer',
            v => Number(v) > 0 || 'Amount must be a positive integer',
        ],
        }),
        methods : {
            submit(){
                this.isLoading = true
                axios({
                    url: API_URL + '/faces?id1='+this.id1+'&id2='+this.id2,
                    method: 'get',
                }).then((response) => {
                    console.log(response)
                    this.$emit('generated', response.data.imgs_bytes, response.data.ids)
                }).catch((e) => {
                    alert(errorMessage(e))
                    console.log(e)
                }).finally(() => {
                    this.isLoading = false
                })
            }
        }
    }
</script>