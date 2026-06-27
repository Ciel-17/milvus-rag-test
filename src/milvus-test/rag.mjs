import "dotenv/config"
import {ChatOpenAI, OpenAIEmbeddings} from "@langchain/openai";
import {MilvusClient, MetricType} from "@zilliz/milvus2-sdk-node";

const COLLECTION_NAME = 'ai_diary';
const VECTOR_DIMENSION = 1024;

// 初始化 OpenAI Chat 模型
const model = new ChatOpenAI({
    model: process.env.MODEL_NAME,
    apiKey: process.env.OPENAI_API_KEY,
    temperature: 0.7,
    configuration: {
        baseURL: process.env.OPENAI_BASE_URL
    }
})

// 初始化 Embeddings 模型
const embeddings = new OpenAIEmbeddings({
    model: process.env.EMBEDDINGS_MODEL_NAME,
    apiKey: process.env.OPENAI_API_KEY,
    configuration: {
        baseURL: process.env.OPENAI_BASE_URL
    },
    dimensions: VECTOR_DIMENSION,
})

// 初始化 Milvus 客户端
const client = new MilvusClient({
    address: "localhost:19530"
})

/**
  * 获取文本的向量嵌入
  */
async function getEmbeddings(text) {
    return embeddings.embedQuery(text);
}

/**
  * 从 Milvus 中检索相关的日记条目
  */
async function retrieveRelevantDiaries(query, topK = 2) {
    try {
        // 生成问题的向量
        const queryEmbedding = await getEmbeddings(query);

        // 在 Milvus 中搜索相似的日记
        const searchResult = await client.search({
            collection_name: COLLECTION_NAME,
            vector: queryEmbedding,
            limit: topK,
            metric_type: MetricType.COSINE,
            output_fields: ["id", "content", "date", "mood", "tags"]
        })

        return searchResult.results;

    } catch (error) {
        console.error('检索日记时出错:', error.message);
        return [];
    }
}

/**
  * 使用 RAG 回答关于日记的问题
  */
async function answerDiaryQuestion(question, k = 2) {
    try {
        console.log('*'.repeat(80))
        console.log("Question:", question)
        console.log('*'.repeat(80))

        // 1. 检索相关日记
        console.log('\n【检索相关日记】');
        const retrievedDiaries = await retrieveRelevantDiaries(question,k)

        if (retrievedDiaries.length === 0){
            console.log('未找到相关日记');
            return '抱歉，我没有找到相关的日记内容。';
        }

        // 2. 打印检索到的日记及相似度
        retrievedDiaries.forEach((diary, i) => {
            console.log(`\n[日记 ${i + 1}] 相似度: ${diary.score.toFixed(4)}`);
            console.log(`日期: ${diary.date}`);
            console.log(`心情: ${diary.mood}`);
            console.log(`标签: ${diary.tags?.join(', ')}`);
            console.log(`内容: ${diary.content}`);
        });

        // 3. 使用检索到的日记作为上下文
        const context = retrievedDiaries.map((diary,i)=>{
            return `
            【日记 ${i + 1}】\n
            日期: ${diary.date}\n
            心情: ${diary.mood}\n
            标签: ${diary.tags?.join(', ')}\n
            内容: ${diary.content}\n`;
        }).join('\n\n━━━━━\n\n')

        // 4.构建prompt
        const prompt = `你是一个温暖贴心的 AI 日记助手。基于用户的日记内容回答问题，用亲切自然的语言。
        请根据以下日记内容回答问题：
        ${context}
        
        用户问题: ${question}
        
        回答要求：
        1. 如果日记中有相关信息，请结合日记内容给出详细、温暖的回答
        2. 可以总结多篇日记的内容，找出共同点或趋势
        3. 如果日记中没有相关信息，请温和地告知用户
        4. 用第一人称"你"来称呼日记的作者
        5. 回答要有同理心，让用户感到被理解和关心
        
        AI 助手的回答:`;

        // 5. 使用模型生成答案
        const response = await model.invoke(prompt)
        console.log('\n【模型回答】:');
        console.log(response.content);
        console.log('\n')
        console.log('*'.repeat(80))

        return response.content

    } catch (error) {
        console.error('回答问题时出错:', error.message);
        return '抱歉，处理您的问题时出现了错误。';
    }
}

async function main(){
    try {
        console.log('连接到 Milvus...');
        await client.connectPromise;
        console.log('✓ 已连接\n');

        await answerDiaryQuestion("我最近做了什么让我感到快乐的事情？",2);
    } catch (error) {
        console.error('错误:', error.message);
    }
}
main()