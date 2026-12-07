<template>
<v-container style="width: 70vw">
    <v-form v-model="valid" @submit="submit">
        <v-text-field
            v-model="amount"
            :rules="amountRules"
            label="Amount"
            required
            type="number"
        ></v-text-field>
        <v-btn
        color="primary"
        class="mr-4"
        type="submit"
        :disabled="isLoading"
        >
        Generate
        </v-btn>
        <v-progress-circular
                    indeterminate
                    color="primary"
                    v-if="isLoading"
        ></v-progress-circular>
    </v-form>
</v-container>
</template>

<script>
    import axios from 'axios'
    import { API_URL, errorMessage } from '../api'
    export default {
        data: () => ({
        isLoading: false,
        valid: false,
        amount: '',
        amountRules: [
            v => !!v || 'Amount is required',
            v => Number.isInteger(Number(v)) || 'Amount must be an integer',
            v => Number(v) > 0 || 'Amount must be a positive integer',
        ],
        }),
        methods : {
            submit(){
                let formData = new FormData();
                formData.append('amount', this.amount)
                this.isLoading = true
                axios({
                    url: API_URL + '/faces',
                    method: 'post',
                    data: formData,
                    headers: { "Content-Type": "multipart/form-data" },
                }).then((response) => {
                    this.$emit('generated', response.data.imgs_bytes, response.data.zs)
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