import "dotenv/config";
import { MilvusClient, MetricType } from '@zilliz/milvus2-sdk-node';
import { OpenAIEmbeddings } from "@langchain/openai";

const COLLECTION_NAME = 'ai_diary';
const VECTOR_DIM = 1024;

const embeddings = new OpenAIEmbeddings({
    apiKey: process.env.OPENAI_API_KEY,
    model: process.env.EMBEDDINGS_MODEL_NAME,
    configuration: {
        baseURL: process.env.OPENAI_BASE_URL
    },
    dimensions: VECTOR_DIM
});

const client = new MilvusClient({
    address: 'localhost:19530'
})

async function getEmbeddings(text) {
    //
    return embeddings.embedQuery(text);
}

async function main() {
    try {
        console.log('Connecting to Milvus...');
        await client.connectPromise;
        console.log('✓ Connected\n');

        // 向量搜索
        const query = '我想看看关于做饭、学习的日记';
        console.log(`Query: "${query}"\n`);
        
        // 查询集合
        const queryVector = await getEmbeddings(query);
        const searchResult = await client.search({
            collection_name: COLLECTION_NAME,
            vectors: queryVector,
            limit: 2,
            metric_type: MetricType.COSINE,
            output_fields: ['id', 'content', 'date', 'mood', 'tags'],
        })
        console.log(`Found ${searchResult.results.length} results:\n`);
        searchResult.results.forEach((item, index) => {
            console.log(`${index + 1}. [Score: ${item.score.toFixed(4)}]`);
            console.log(`   ID: ${item.id}`);
            console.log(`   Date: ${item.date}`);
            console.log(`   Mood: ${item.mood}`);
            console.log(`   Tags: ${item.tags?.join(', ')}`);
            console.log(`   Content: ${item.content}\n`);
        });
    } catch (err) {
        console.error('Error:', err.message);
    }
}
main();